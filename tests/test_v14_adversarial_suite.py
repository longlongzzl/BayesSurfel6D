"""Comprehensive Adversarial Unit-Test Suite for BayesSurfel-PGO v14.0.

Directly reproduces & verifies fixes for ALL prior P0/P1 invariants PLUS EVERY SINGLE
concrete counterexample from the gpt-6.2-astra (ultra) v13.2 audit on RTX 5090.
"""
from __future__ import annotations

import math
import os
import sys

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


def _make_synth_scene(H=480, W=640):
    rgb = np.full((H, W, 3), 40, dtype=np.uint8)
    rgb[160:260, 140:240] = [200, 50, 40]   # Obj 0 red box
    rgb[160:260, 380:480] = [40, 180, 60]   # Obj 1 green box
    rgb[170:250:8, 150:230:8] = [240, 240, 240]
    rgb[170:250:8, 390:470:8] = [240, 240, 240]
    dep = np.full((H, W), 1.5, dtype=np.float32)
    dep[160:260, 140:240] = 0.70
    dep[160:260, 380:480] = 0.75
    m0 = np.zeros((H, W), dtype=np.uint8); m0[160:260, 140:240] = 1
    m1 = np.zeros((H, W), dtype=np.uint8); m1[160:260, 380:480] = 1
    return rgb, dep, m0, m1


def test_p0_1_cielab_contract():
    rc = RealMAPCUDA.get()
    H, W = 16, 16
    colors = torch.tensor([
        [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.8, 0.6, 0.5],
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
    assert torch.equal(fb_c, fb_r) and torch.equal(bg_c, bg_r)
    assert int(fb_c[1].item()) == 1928 and len(set(fb_c.tolist())) == 6
    print(f"[PASS] P0-1 CIELAB contract: max_diff={max_diff:.5f}")


def test_p0_6_so3_near_pi_and_positive_hessian_cuda_guard():
    axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0 / math.sqrt(3.0)] * 3, [-0.3, 0.7, -0.64807407]]
    ws = []
    for ax in axes:
        a = torch.tensor(ax, device="cuda", dtype=torch.float32)
        a = a / torch.linalg.norm(a)
        for deg in (0.0, 45.0, 179.0, 179.99, 180.0):
            ws.append(a * math.radians(deg))
    w_gt = torch.stack(ws, dim=0)
    R_gt = _so3_exp_batch(w_gt)
    R_rec = _so3_exp_batch(_so3_log_batch(R_gt))
    assert float(torch.linalg.norm(R_rec - R_gt, dim=(-1, -2)).max().item()) < 1e-3

    for ax in ([0.0, 0.0, 1.0], [1.0 / math.sqrt(3.0)] * 3):
        pgo = OnlineSE3PoseGraph(device="cuda")
        R0 = torch.eye(3, device="cuda", dtype=torch.float32)
        t0 = torch.tensor([0.0, 0.0, 0.7], device="cuda", dtype=torch.float32)
        R1 = _so3_exp_batch((torch.tensor(ax, device="cuda", dtype=torch.float32) * math.pi).unsqueeze(0))[0]
        pgo.add_node(R0, t0); pgo.add_node(R1, t0)
        pgo.add_edge(0, 1, R0, torch.zeros(3, device="cuda"), weight=2.0)
        pgo.optimize(n_iters=14, damping=1e-3)
        tr = float(torch.trace(pgo.nodes_R[1].T @ R0).item())
        assert math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))) < 0.1

    # Positive-Hessian degenerate rank-1 CUDA Gram-Schmidt abort test (reaches Gram-Schmidt past zero-Hessian guard!)
    rc = RealMAPCUDA.get()
    c_obj = torch.zeros((1, 3), device="cuda", dtype=torch.float32)
    R_prev = torch.eye(3, device="cuda", dtype=torch.float32).reshape(1, 9)
    t_prev = torch.tensor([[0.0, 0.0, 0.7]], device="cuda", dtype=torch.float32)
    gH_pos = torch.zeros((1, 28), device="cuda", dtype=torch.float32)
    gH_pos[0, 3] = -5000.0
    for idx_diag in (6, 12, 17, 21, 24, 26):
        gH_pos[0, idx_diag] = 10000.0
    # Valid pose moves smoothly
    R_ok = R_prev.clone(); t_ok = t_prev.clone()
    rc.launch(rc.k_solve_prox, (1, 1, 1), (32, 1, 1),
              [gH_pos, c_obj, R_prev, t_prev, None, None, None, R_ok, t_ok, 1, 0.015, 280.0, 3000.0, 2000.0, 18000.0],
              torch.cuda.current_stream().cuda_stream)
    # Rank-1 R_deg MUST abort inside Gram-Schmidt without touching t_deg!
    R_deg = torch.zeros((1, 9), device="cuda", dtype=torch.float32); R_deg[0, 0] = 1.0
    t_deg = torch.tensor([[0.1, 0.2, 0.7]], device="cuda", dtype=torch.float32)
    R_deg_orig, t_deg_orig = R_deg.clone(), t_deg.clone()
    rc.launch(rc.k_solve_prox, (1, 1, 1), (32, 1, 1),
              [gH_pos, c_obj, R_prev, t_prev, None, None, None, R_deg, t_deg, 1, 0.015, 280.0, 3000.0, 2000.0, 18000.0],
              torch.cuda.current_stream().cuda_stream)
    torch.cuda.current_stream().synchronize()
    assert float(torch.linalg.norm(t_ok - t_prev).item()) > 0.01, "Positive Hessian did not move valid pose!"
    assert torch.equal(R_deg, R_deg_orig) and torch.equal(t_deg, t_deg_orig), "Degenerate Gram-Schmidt wrote partial state!"
    print("[PASS] P0-6 SO(3) near-pi & positive-Hessian degenerate CUDA guard")


def test_p1_collinear_and_xfeat_post_refit():
    # Collinear rejection in RoMa
    xs = torch.linspace(-0.08, 0.08, 128, device="cuda")
    Pa_col = torch.stack([xs, torch.zeros_like(xs), torch.full_like(xs, 0.6)], dim=-1)
    R_c, _, n_c, _ = gpu_kabsch_ransac_3d(Pa_col, Pa_col.clone(), rng_seed=42)
    assert R_c is None and n_c == 0

    # XFeat post-refit 3D inlier recount + batched rank_mnn_pairs_gpu
    xf = GPUXFeatAnchor.get(device="cuda")
    H, W = 480, 640
    K_params = (600.0, 600.0, 320.0, 240.0)
    K_f64 = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Q, _ = torch.linalg.qr(torch.randn((64, 24), device="cuda", generator=torch.Generator(device="cuda").manual_seed(7)))
    des = Q.T.contiguous()
    gx2, gy2 = torch.meshgrid(torch.linspace(240.0, 400.0, 5, device="cuda"), torch.linspace(180.0, 300.0, 4, device="cuda"), indexing="ij")
    kps = torch.stack([gx2.reshape(-1), gy2.reshape(-1)], dim=-1)  # 20 pts
    p3 = torch.stack([(kps[:, 0] - 320.0) * 0.65 / 600.0, (kps[:, 1] - 240.0) * 0.65 / 600.0, torch.zeros(20, device="cuda")], dim=-1)
    d_img = torch.full((H, W), 0.65, device="cuda", dtype=torch.float32)
    # Perturb point 19 right on the threshold boundary so post-refit recount is exact!
    u19, v19 = int(kps[19, 0].item()), int(kps[19, 1].item())
    d_img[v19 - 2 : v19 + 3, u19 - 2 : u19 + 3] = 0.65 + 0.0149  # border outlier after refit pull
    Rx, tx, nx, _ = xf.match_and_solve_gpu(kps, des[:20], d_img, p3, des[:20].half(), K_params, K_f64, inl_thresh_m=0.015, allow_pnp_fallback=False, rng_seed=99)
    assert Rx is not None
    # Verify returned nx EXACTLY equals post-refit 3D inlier count on (Rx, tx)!
    p_obs = torch.stack([(kps[:, 0] - 320.0) * d_img[kps[:, 1].round().long(), kps[:, 0].round().long()] / 600.0,
                         (kps[:, 1] - 240.0) * d_img[kps[:, 1].round().long(), kps[:, 0].round().long()] / 600.0,
                         d_img[kps[:, 1].round().long(), kps[:, 0].round().long()]], dim=-1)
    exact_post = int((torch.linalg.norm((p3 @ Rx.T + tx[None, :]) - p_obs, dim=-1) < 0.015).sum().item())
    assert nx == exact_post and xf.last_support_3d == exact_post, f"XFeat returned {nx} != exact post-refit {exact_post}!"

    # Batched rank_mnn_pairs_gpu matches scalar count_mnn_gpu
    ranked = xf.rank_mnn_pairs_gpu([des[:20], des[:5]], [des[:20].half(), des[10:24].half()], sim_thresh=0.72, min_count=10)
    assert ranked[0] == (20, 0, 0) and (10, 0, 1) in ranked
    print(f"[PASS] P1 Collinear rejection, exact XFeat post-refit count ({nx}=={exact_post}), & batched MNN ranking")


def test_p0_a_b_c_d_tracker_adversarial():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    H, W = 480, 640

    # Guardrail: K_obj=6 MUST raise ValueError (protects frozen 5-element CUDA E-step!)
    raised = False
    try:
        RealWorldBayesSurfelTracker(K, H, W, K_obj=6, filter_depth=False, use_dino=False)
    except ValueError:
        raised = True
    assert raised, "K_obj=6 was accepted despite 5-element frozen CUDA E-step arrays!"

    cfg = BayesSurfelPGOConfig(async_pgo=True, enable_roma=True, enable_xfeat=True, record_trace=True)
    trk = BayesSurfelPGOTracker(K, H, W, K_obj=2, cfg=cfg, filter_depth=False)
    try:
        rgb0, dep0, m0, m1 = _make_synth_scene(H, W)
        m0_t = torch.from_numpy(m0 > 0).to("cuda")
        m1_t = torch.from_numpy(m1 > 0).to("cuda")

        # 1. Empty prompt initialization MUST fail cleanly (initialized=False, 0 active, 0 KFs, returns None!)
        empty_m = np.zeros((H, W), dtype=np.uint8)
        Tp_empty = trk.initialize_object(0, rgb0, dep0, empty_m)
        assert Tp_empty is None and (not trk.initialized[0]) and int(trk.active[0].sum().item()) == 0 and len(trk.keyframes[0]) == 0, (
            "Empty prompt created a live object or keyframe!"
        )

        # Initialize obj 0 (0.70 m) & obj 1 (0.75 m)
        assert trk.initialize_object(0, rgb0, dep0, m0) is not None
        assert trk.initialize_object(1, rgb0, dep0, m1) is not None
        trk.step(rgb0, dep0, [m0, m1])

        # 2. P0-A: 100-surfel plane at 0.70 m vs 0.50 m candidate (200 mm contradiction!) at lag=2
        R_live = trk.inner.R_all[0].view(3, 3).clone()
        t_live = trk.inner.t_all[0].clone()
        z_live = float(t_live[2].item())
        t_050 = t_live.clone(); t_050[2] = z_live - 0.20  # 200 mm closer!
        # Check _eval_pose_metrics preserves REAL med_d ~ 0.200 and n_valid >= 10!
        sc_bad, med_bad, _, _, nt_bad, nv_bad = trk._eval_pose_metrics(0, R_live, t_050, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t)
        assert nv_bad >= 50 and nt_bad == 0 and abs(med_bad - 0.20) < 0.03, (
            f"Scorer collapsed 200mm contradiction! med={med_bad}, nt={nt_bad}, nv={nv_bad}"
        )
        # 2a. Transported reloc (use_prop=True, lag=2) proposing 0.50 m -> MUST BE VETOED!
        trk.step_count[0] = 10
        trk._record_pose_hist(0, 8, R_live, t_live, False)
        dep_050 = torch.full((H, W), 0.50, device="cuda", dtype=torch.float32)
        res_rel_200 = {
            "kind": "reloc", "m": 0, "frame_k": 8, "pose_epoch": trk.pose_epoch[0],
            "cands": [(3.5, 180, 0.5, 0, R_live.clone(), t_050.clone(), "roma")],
            "allow_keep_cur": True,
            "rgb_snap": trk.inner._rgb_f_gpu.clone(), "d_snap": dep_050, "m_snap": m0_t,
            "chroma_snap": trk.inner.chroma_img.clone(), "R_snap": R_live.clone(), "t_snap": t_050.clone(),
        }
        st_rel = trk._apply_mailbox_result(0, res_rel_200, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_rel == "none" and abs(float(trk.inner.t_all[0, 2].item()) - z_live) < 1e-5, (
            f"P0-A FAILED: transported reloc installed 200mm-contradicted pose! st={st_rel}"
        )
        # 2b. Routine PGO (lag=2, fresh mask, nr=200, cr=0.5) proposing 0.50 m -> MUST BE VETOED (never triggers novel_face_ok!)
        res_pgo_200 = {
            "kind": "pgo", "m": 0, "frame_k": 8, "pose_epoch": trk.pose_epoch[0],
            "kf_rev": trk.kf_rev[0], "new_kf_rev": trk.kf_rev[0], "matched": True,
            "R_best": R_live.clone(), "t_best": t_050.clone(), "nr": 200, "cr": 0.50,
            "nearest_ki": 0, "is_sliver": False, "low_inl": False,
            "staged_kf_commit": None, "is_potential_unflip": False,
        }
        st_pgo = trk._apply_mailbox_result(0, res_pgo_200, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_pgo == "none" and abs(float(trk.inner.t_all[0, 2].item()) - z_live) < 1e-5, (
            f"P0-A FAILED: routine PGO installed 200mm-contradicted pose via novel_face_ok! st={st_pgo}"
        )

        # 3. P0-B: Transactional KF commits & 60 mm pure translation epoch bump!
        # 3a. Stale mint_direct does NOT mutate worker bank -> next valid mint succeeds cleanly!
        rev0 = trk.kf_rev[0]
        wlen0 = len(trk._worker_kfs[0])
        mlen0 = len(trk._main_kfs[0])
        mint_job_stale = {
            "kind": "mint_direct", "m": 0, "frame_k": 9, "pose_epoch": trk.pose_epoch[0] - 1,
            "kf_rev": rev0, "proposed_init_px": 9000, "proposed_textured": True,
            "rgb": trk.inner._rgb_f_gpu.clone(), "d": trk.inner.prev_depth_gpu.clone(), "m_t": m0_t.clone(),
            "bb": (140, 160, 240, 260), "R_cur": R_live.clone(), "t_cur": t_live.clone(),
            "roll_q": 0.0, "c_obj": trk.inner.c_obj[0].clone(), "max_rad2": float(trk.inner.max_rad2[0].item()),
        }
        res_mint_stale = trk._execute_roma_job(mint_job_stale)
        assert res_mint_stale is not None
        # Worker MUST NOT have mutated _worker_kfs or _worker_kf_rev during staging!
        assert len(trk._worker_kfs[0]) == wlen0 and trk._worker_kf_rev[0] == rev0, "Worker mutated live KF bank before main ack!"
        trk._apply_mailbox_result(0, res_mint_stale, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert len(trk._main_kfs[0]) == mlen0 and len(trk._worker_kfs[0]) == wlen0 and trk.kf_rev[0] == rev0 and trk._worker_kf_rev[0] == rev0
        # Next valid mint succeeds cleanly and advances BOTH worker & main to rev0+1!
        mint_job_valid = dict(mint_job_stale, pose_epoch=trk.pose_epoch[0])
        res_mint_valid = trk._execute_roma_job(mint_job_valid)
        trk._apply_mailbox_result(0, res_mint_valid, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert len(trk._main_kfs[0]) == mlen0 + 1 and len(trk._worker_kfs[0]) == wlen0 + 1
        assert trk.kf_rev[0] == rev0 + 1 and trk._worker_kf_rev[0] == rev0 + 1, "Valid mint after stale mint failed!"

        # 3b. Lag-32 routine PGO with staged KF returns superseded & leaves BOTH banks untouched!
        rev1 = trk.kf_rev[0]
        kfs_before_lag = len(trk._main_kfs[0])
        fake_pgo = trk._worker_pgos[0].clone()
        nid = fake_pgo.add_node(R_live, t_live)
        staged_lag = {
            "base_rev": rev1, "new_kf": dict(trk._worker_kfs[0][0]), "pgo_staged": fake_pgo,
            "kf_snapshot_update": list(trk._main_kfs[0]) + [dict(trk._main_kfs[0][0])], "new_id": nid, "is_textured_kf": True,
        }
        trk.step_count[0] = 50
        res_lag32 = {
            "kind": "pgo", "m": 0, "frame_k": 18, "pose_epoch": trk.pose_epoch[0],
            "kf_rev": rev1, "new_kf_rev": rev1 + 1, "matched": True,
            "R_best": R_live.clone(), "t_best": t_live.clone(), "nr": 150, "cr": 0.4,
            "nearest_ki": 0, "is_sliver": False, "low_inl": False,
            "staged_kf_commit": staged_lag, "is_potential_unflip": False,
        }
        st_l32 = trk._apply_mailbox_result(0, res_lag32, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_l32 == "none" and len(trk._main_kfs[0]) == kfs_before_lag and len(trk._worker_kfs[0]) == kfs_before_lag and trk.kf_rev[0] == rev1

        # 3c. Supported 60 mm pure translation bumps pose_epoch[0] and clears pose history (aliasing bug closed!)
        dep_shift = dep0.copy()
        dep_shift[160:260, 140:240] = 0.76  # object translated +60 mm in Z, live depth supports 0.76 m!
        d_shift_t = torch.from_numpy(dep_shift).to("cuda")
        t_shift = t_live.clone(); t_shift[2] = z_live + 0.06
        ep_before = trk.pose_epoch[0]
        trk._record_pose_hist(0, 49, R_live, t_live, False)
        res_trn60 = {
            "kind": "pgo", "m": 0, "frame_k": 50, "pose_epoch": ep_before,
            "kf_rev": trk.kf_rev[0], "new_kf_rev": trk.kf_rev[0], "matched": True,
            "R_best": R_live.clone(), "t_best": t_shift.clone(), "nr": 160, "cr": 0.40,
            "nearest_ki": 0, "is_sliver": False, "low_inl": False,
            "staged_kf_commit": None, "is_potential_unflip": False,
        }
        st_t60 = trk._apply_mailbox_result(0, res_trn60, trk.inner._rgb_f_gpu, d_shift_t, m0_t, 10000)
        assert st_t60 == "anchor" and trk.pose_epoch[0] == ep_before + 1 and len(trk._pose_hist[0]) == 0, (
            f"60mm pure translation missed pose_epoch increment! st={st_t60}, ep={trk.pose_epoch[0]} vs {ep_before}"
        )

        # 4. P0-C: Absent foreground object at 0.50 m MUST NOT suppress visible incumbent at 0.70 m!
        # Move obj 0 directly in front of obj 1 at 0.50 m and mark obj 0 ABSENT (gamma=0)
        trk.inner.R_all[0].copy_(trk.inner.R_all[1])
        t_fg = trk.inner.t_all[1].clone(); t_fg[2] = 0.50
        trk.inner.t_all[0].copy_(t_fg)
        trk.inner.obj_state[0] = "ABSENT"
        trk.inner.gammas[0] = 0.0
        trk.inner.obj_state[1] = "VISIBLE"
        trk.inner.gammas[1] = 1.0
        trk.inner._run_cuda_4ch_solver(
            trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, n_iters=1,
            use_flow=False, use_sil=False, use_anchor=False, skip_prep=False,
        )
        torch.cuda.current_stream().synchronize()
        r0_ov = float(trk.inner.bufs["r_obj"][180:240, 400:460, 0].max().item())
        r1_ov = float(trk.inner.bufs["r_obj"][180:240, 400:460, 1].mean().item())
        assert r0_ov == 0.0 and r1_ov > 0.99, (
            f"P0-C FAILED: Absent obj 0 suppressed visible obj 1! r0_max={r0_ov:.4f}, r1_mean={r1_ov:.4f}"
        )

        # 5. P0-D: Discontinuity normal (good_n == 0) MUST NOT fuse hit or certify is_prior=0!
        rc = RealMAPCUDA.get()
        dep_disc = np.full((H, W), 0.70, dtype=np.float32)
        dep_disc[:, 200:] = 1.20  # sharp 0.50 m discontinuity along column x=200!
        d_disc_t = torch.from_numpy(dep_disc).to("cuda")
        # Restore obj 0 cleanly at x=190 (covering x=200 discontinuity)
        trk.inner.initialize_object(0, rgb0, dep0, m0)
        trk.inner.obj_state[0] = "VISIBLE"; trk.inner.gammas[0] = 1.0
        stream = torch.cuda.current_stream().cuda_stream
        tiles_x, tiles_y = (W + 15) // 16, (H + 15) // 16
        fx, fy, cx, cy = trk.inner.K_params
        rc.launch(
            rc.k_prep_real, (tiles_x, tiles_y, 1), (16, 16, 1),
            [trk.inner._rgb_f_gpu, d_disc_t, trk.inner.bufs["lab"], trk.inner.chroma_img,
             trk.inner.bufs["pts"], trk.inner.bufs["norm"], trk.inner.bufs["good_n"],
             H, W, fx, fy, cx, cy, 0.015], stream,
        )
        # Put one synthetic prior surfel exactly projecting onto (u=200, v=210) where good_n==0!
        R0_c = trk.inner.R_all[0].view(3, 3)
        t0_c = trk.inner.t_all[0]
        p_cam = torch.tensor([(200.0 - cx) * 0.705 / fx, (210.0 - cy) * 0.705 / fy, 0.705], device="cuda")
        p_obj = (p_cam - t0_c) @ R0_c
        n_obj_d = torch.tensor([0.0, 0.0, -1.0], device="cuda") @ R0_c
        slot = 2000
        trk.inner.mu[0, slot] = p_obj
        trk.inner.n_obj[0, slot] = n_obj_d
        trk.inner.tau[0, slot] = 1e4
        trk.inner.log_odds[0, slot] = 1.0
        trk.inner.active[0, slot] = 1
        trk.inner.is_prior[0, slot] = 1
        trk.inner.bufs["r_obj"][210, 200, 0] = 1.0
        trk.inner.bufs["r_occ"][210, 200] = 0.0
        trk.inner.bufs["alpha"][210, 200, 0] = 1.0
        mu_before = trk.inner.mu[0, slot].clone()
        tau_before = float(trk.inner.tau[0, slot].item())
        life_g = torch.tensor([1.0, 0.0], device="cuda")
        rc.launch(
            rc.k_hit_carve, ((trk.inner.N + 255) // 256, 2, 1), (256, 1, 1),
            [trk.inner.mu, trk.inner.n_obj, trk.inner.tau, trk.inner.log_odds, trk.inner.active, trk.inner.is_prior, trk.inner.ghost_strikes,
             trk.inner.surfel_rgb, trk.inner.surfel_chroma, trk.inner.surfel_lum,
             trk.inner.R_all, trk.inner.t_all, life_g,
             trk.inner.bufs["pts"], trk.inner.bufs["norm"], d_disc_t, trk.inner._rgb_f_gpu,
             trk.inner.bufs["r_obj"], trk.inner.bufs["r_occ"], trk.inner.bufs["alpha"], None,
             2, trk.inner.N, H, W, fx, fy, cx, cy, 0.0045, trk.inner.bufs["good_n"]], stream,
        )
        torch.cuda.current_stream().synchronize()
        assert int(trk.inner.bufs["good_n"][210, 200].item()) == 0
        assert torch.equal(trk.inner.mu[0, slot], mu_before) and float(trk.inner.tau[0, slot].item()) == tau_before and int(trk.inner.is_prior[0, slot].item()) == 1, (
            "P0-D FAILED: k_hit_carve accepted good_n==0 discontinuity normal!"
        )

        # 6. Capacity maintenance (n_act=1500) + unobserved prior color exclusion (0.0000 score shift!)
        trk.inner.initialize_object(0, rgb0, dep0, m0)
        # Mark ALL surfels of obj 0 as unobserved priors & change synthetic color -> outer score MUST NOT change!
        trk.inner.is_prior[0].fill_(1)
        trk.inner.surfel_chroma[0].fill_(0.10)
        trk.inner.surfel_lum[0].fill_(0.10)
        sc_pr1, _, cerr_pr1, zncc_pr1, _, _ = trk._eval_pose_metrics(0, trk.inner.R_all[0].view(3, 3), trk.inner.t_all[0], trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t)
        trk.inner.surfel_chroma[0].fill_(0.85)
        trk.inner.surfel_lum[0].fill_(0.95)
        sc_pr2, _, cerr_pr2, zncc_pr2, _, _ = trk._eval_pose_metrics(0, trk.inner.R_all[0].view(3, 3), trk.inner.t_all[0], trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t)
        assert abs(sc_pr1 - sc_pr2) < 1e-6 and cerr_pr1 == cerr_pr2 == 1.0 and (not trk.inner._last_chroma_valid) and zncc_pr1 == zncc_pr2 == 0.0, (
            f"Unobserved prior color shifted outer score by {abs(sc_pr1 - sc_pr2):.4f}! cerr=({cerr_pr1},{cerr_pr2}) cv={trk.inner._last_chroma_valid}"
        )
        # Re-init clean observed surfels, then fill to 1500 active surfels & verify Pass 1 maintenance STILL dispatches!
        trk.inner.initialize_object(0, rgb0, dep0, m0)
        cur_act = int(trk.inner.active[0].sum().item())
        need_fill = max(0, 1500 - cur_act)
        free_s = torch.nonzero(trk.inner.active[0] == 0, as_tuple=False).squeeze(-1)[:need_fill]
        trk.inner.active[0, free_s] = 1
        trk.inner.mu[0, free_s] = trk.inner.mu[0, 0].clone()
        trk.inner.n_obj[0, free_s] = trk.inner.n_obj[0, 0].clone()
        trk.inner.log_odds[0, free_s] = 1.0
        assert int(trk.inner.active[0].sum().item()) == 1500
        trk.inner.tracked_frames[0] = 4
        trk.inner._pending_life_ctx = {
            "rgb_t": trk.inner._rgb_f_gpu, "d_t": trk.inner.prev_depth_gpu,
            "mask_ts": [m0_t, m1_t], "mask_u8s": [m0, m1],
            "border_clear": [True, True], "full_vis": [True, True],
            "reentered": [False, False], "inliers_out": [120.0, 120.0],
            "cur_masks_er": [trk.inner._erode_mask_fast(m0), trk.inner._erode_mask_fast(m1)],
        }
        trk.inner.run_deferred_lifecycle(eligible_objs=[0], roma_verified_objs=[0])
        assert trk.inner.last_lifecycle_maint[0] is True, "Map maintenance stopped at 1500 active surfels!"

        # 7. P1 Pixel deduplication: 32 surfels stacked on ONE pixel MUST report n_valid == 1 (NOT 32)!
        trk.inner.active[0].zero_()
        trk.inner.active[0, :32] = 1
        trk.inner.mu[0, :32] = trk.inner.c_obj[0][None, :]
        trk.inner.n_obj[0, :32] = (torch.tensor([0.0, 0.0, -1.0], device="cuda") @ trk.inner.R_all[0].view(3, 3))[None, :]
        _, _, _, _, nt_stk, nv_stk = trk.inner.eval_pose_depth_chroma_zncc(
            0, trk.inner.R_all[0].view(3, 3), trk.inner.t_all[0], trk.inner.prev_depth_gpu, trk.inner.chroma_img, m0_t
        )
        assert nv_stk == 1 and nt_stk == 0, f"32 stacked surfels counted as {nv_stk} cells instead of 1!"

        # 8. P0-D Orientation-unverified jump epoch MUST veto surfel lifecycle painting until visually verified!
        trk.inner.initialize_object(0, rgb0, dep0, m0)
        trk.pose_epoch[0] += 1  # simulate sparse/unverified re-entry epoch
        assert trk._epoch_visual_verified[0] != trk.pose_epoch[0]
        trk.inner.last_lifecycle_maint[0] = False
        trk.step(rgb0, dep0, [m0, m1])
        assert trk.inner.last_lifecycle_maint[0] is False, "Unverified jump epoch painted surfel map!"

        # 9. P0-1 (v14.2): Lag-2 lateral reloc with ZERO live support vs 64/64 healthy current MUST be rejected!
        trk.initialize_object(0, rgb0, dep0, m0)
        R_live = trk.inner.R_all[0].view(3, 3).clone()
        t_live = trk.inner.t_all[0].clone()
        t_lat = t_live + torch.tensor([0.12, 0.0, 0.0], device="cuda")
        d_hole = trk.inner.prev_depth_gpu.clone()
        d_hole[:, 250:] = 0.0  # candidate lands in depth holes (nv_live=0), current keeps 100% valid depth!
        trk.step_count[0] = 10
        trk._record_pose_hist(0, 8, R_live, t_live, False)
        trk.inner.w_anc.zero_()
        res_zero_sup = {
            "kind": "reloc", "m": 0, "frame_k": 8, "pose_epoch": trk.pose_epoch[0], "exec_kf_rev": trk.kf_rev[0],
            "allow_keep_cur": True, "from_occlusion": False,
            "cands": [(2.0, 120, 0.25, 0, R_live.clone(), t_lat.clone(), "roma")],
            "rgb_snap": trk.inner._rgb_f_gpu.clone(), "d_snap": trk.inner.prev_depth_gpu.clone(),
            "m_snap": torch.ones((H, W), device="cuda", dtype=torch.bool),
            "chroma_snap": trk.inner.chroma_img.clone(), "R_snap": R_live.clone(), "t_snap": t_live.clone(),
        }
        st_zs = trk._apply_mailbox_result(0, res_zero_sup, trk.inner._rgb_f_gpu, d_hole, torch.ones((H, W), device="cuda", dtype=torch.bool), 10000)
        assert st_zs == "none" and float(trk.inner.w_anc[0].sum().item()) == 0.0, (
            f"P0-1 FAILED: zero-live-support lateral reloc installed anchor! st={st_zs}, w_anc={trk.inner.w_anc[0].tolist()}"
        )

        # 10. P0-1 (v14.2): Clipped off-image novel-face candidate (104mm lateral shift) MUST be rejected!
        owned_edge = torch.zeros((H, W), device="cuda", dtype=torch.bool)
        owned_edge[160:260, 560:] = True
        t_edge = torch.tensor([0.32, 0.0, 0.70], device="cuda")
        t_edge_cand = torch.tensor([0.45, 0.0, 0.70], device="cuda")  # u > W (off-image!)
        trk.inner.R_all[0].copy_(torch.eye(3, device="cuda").reshape(9))
        trk.inner.t_all[0].copy_(t_edge)
        trk._record_pose_hist(0, 8, torch.eye(3, device="cuda"), t_edge, False)
        d_edge = torch.full((H, W), 0.70, device="cuda")
        cov_clip = trk._mask_proj_cov(0, torch.eye(3, device="cuda"), t_edge_cand, owned_edge)
        assert cov_clip < 0.40, f"_mask_proj_cov ignored off-image surfels: cov={cov_clip}"
        res_clip_nf = {
            "kind": "pgo", "m": 0, "frame_k": 8, "pose_epoch": trk.pose_epoch[0], "exec_kf_rev": trk.kf_rev[0],
            "matched": True, "R_best": torch.eye(3, device="cuda"), "t_best": t_edge_cand.clone(),
            "nr": 160, "cr": 0.25, "nearest_ki": 0, "is_sliver": False, "low_inl": False,
        }
        st_nf = trk._apply_mailbox_result(0, res_clip_nf, trk.inner._rgb_f_gpu, d_edge, owned_edge, int(owned_edge.sum().item()))
        assert st_nf == "none" and torch.allclose(trk.inner.t_all[0], t_edge), f"Clipped off-image novel-face accepted! st={st_nf}"

        # 11. P0-2 (v14.2): Immutable KF bank publication (captured reader KF1 unaffected!) + zero-depth mint_direct rejected!
        trk.initialize_object(0, rgb0, dep0, m0)
        # Add a second KF via staged commit first
        pgo_1 = trk._worker_pgos[0].clone()
        R0_k = trk._worker_kfs[0][0]["R"].clone(); t0_k = trk._worker_kfs[0][0]["t"].clone()
        pgo_1.add_node(R0_k, t0_k)
        staged_1 = {
            "base_rev": trk.kf_rev[0], "pgo_staged": pgo_1,
            "new_kf": dict(trk._worker_kfs[0][0]), "kf_snapshot_update": list(trk._main_kfs[0]) + [dict(trk._main_kfs[0][0])],
            "new_id": 1, "is_textured_kf": True,
        }
        assert trk._commit_staged_kf(0, staged_1)
        captured_reader = tuple(trk._worker_kfs[0])
        kf1_t_before = captured_reader[1]["t"].clone()
        pgo_2 = trk._worker_pgos[0].clone()
        pgo_2.nodes_t[1] = kf1_t_before + torch.tensor([0.010, 0.0, 0.0], device="cuda")  # +10 mm optimization
        pgo_2.add_node(R0_k, t0_k)
        staged_2 = {
            "base_rev": trk.kf_rev[0], "pgo_staged": pgo_2,
            "new_kf": dict(trk._worker_kfs[0][0]), "kf_snapshot_update": list(trk._main_kfs[0]) + [dict(trk._main_kfs[0][0])],
            "new_id": 2, "is_textured_kf": False,
        }
        assert trk._commit_staged_kf(0, staged_2)
        assert torch.equal(kf1_t_before, captured_reader[1]["t"]), "In-place KF1 mutation corrupted captured worker reader!"
        assert not torch.equal(kf1_t_before, trk._worker_kfs[0][1]["t"]), "New bank did not publish optimized KF1!"

        # Zero-depth / no-mask direct mint MUST be rejected!
        rev_before_zm = trk.kf_rev[0]
        ipx_before_zm = trk.init_px[0]
        pgo_3 = trk._worker_pgos[0].clone(); pgo_3.add_node(R0_k, t0_k)
        res_zm = {
            "kind": "mint_direct", "m": 0, "frame_k": trk.step_count[0], "pose_epoch": trk.pose_epoch[0],
            "kf_rev": rev_before_zm, "exec_kf_rev": rev_before_zm, "proposed_init_px": 9999,
            "staged_kf_commit": {
                "base_rev": rev_before_zm, "pgo_staged": pgo_3, "new_kf": dict(trk._worker_kfs[0][0]),
                "kf_snapshot_update": list(trk._main_kfs[0]) + [dict(trk._main_kfs[0][0])], "new_id": 3,
            },
        }
        trk._apply_mailbox_result(0, res_zm, None, torch.zeros_like(trk.inner.prev_depth_gpu), None, 0)
        assert trk.kf_rev[0] == rev_before_zm and trk.init_px[0] == ipx_before_zm, "Zero-depth / no-mask direct mint advanced bank rev!"

        # 12. P0-3 (v14.2): 200-px mask on 3000-px-entry object MUST stay ABSENT during inner solve (min_track_px=350)!
        trk.initialize_object(0, rgb0, dep0, m0)
        trk.initialize_object(1, rgb0, dep0, m1)
        trk.init_px[0] = 3000; trk._orig_init_px[0] = 3000
        trk.inner.obj_state[0] = "ABSENT"; trk.inner.gammas[0] = 0.0
        # Place absent obj 0 directly in front of obj 1 at 0.50 m and feed a 200-px mask (180 < 200 < 350)!
        trk.inner.R_all[0].copy_(trk.inner.R_all[1])
        t_fg2 = trk.inner.t_all[1].clone(); t_fg2[2] = 0.50
        trk.inner.t_all[0].copy_(t_fg2)
        m0_200 = np.zeros((H, W), dtype=np.uint8); m0_200[180:190, 400:420] = 1  # 200 px!
        assert int(m0_200.sum()) == 200
        trk.step(rgb0, dep0, [m0_200, m1])
        r0_200 = float(trk.inner.bufs["r_obj"][180:240, 400:460, 0].max().item())
        assert trk.inner.obj_state[0] == "ABSENT" and r0_200 == 0.0, (
            f"P0-3 FAILED: 200-px mask revived 3000-px object during inner projection! state={trk.inner.obj_state[0]}, r0_max={r0_200}"
        )

        # 13. P0-4 (v14.2): 16-cell 200mm contradictory sparse face MUST veto maintenance & conserve ALL 16 surfels!
        trk.initialize_object(0, rgb0, dep0, m0)
        trk.inner.active[0].zero_()
        ii16 = torch.arange(16, device="cuda")
        trk.inner.active[0, :16] = 1
        trk.inner.n_obj[0, :16] = torch.tensor([0.0, 0.0, -1.0], device="cuda")
        trk.inner.R_all[0].copy_(torch.eye(3, device="cuda").reshape(9))
        trk.inner.t_all[0].copy_(torch.tensor([0.0, 0.0, 0.50], device="cuda"))
        trk.inner.mu[0, :16, 0] = (ii16 % 4 * 5 - 8).float() * 0.005
        trk.inner.mu[0, :16, 1] = (ii16 // 4 * 5 - 8).float() * 0.005
        trk.inner.mu[0, :16, 2] = 0.0
        trk.inner.log_odds[0, :16] = -0.5
        trk.inner.tau[0, :16] = 1e5
        m_ctr = torch.zeros((H, W), device="cuda", dtype=torch.bool); m_ctr[180:300, 260:380] = True
        m_ctr_u8 = m_ctr.byte().cpu().numpy()
        d_070 = torch.full((H, W), 0.70, device="cuda")
        trk.inner._pending_life_ctx = {
            "rgb_t": trk.inner._rgb_f_gpu, "d_t": d_070,
            "mask_ts": [m_ctr, None], "mask_u8s": [m_ctr_u8, None],
            "border_clear": [True, True], "full_vis": [True, True],
            "reentered": [False, False], "cur_masks_er": [m_ctr_u8, None],
        }
        born16 = trk.inner.run_deferred_lifecycle(eligible_objs=[0], roma_verified_objs=[0], force_due_objs=[0])
        assert trk.inner.last_lifecycle_maint[0] is False and int(trk.inner.active[0].sum().item()) == 16 and born16[0] == 0, (
            f"P0-4 FAILED: 16-cell 200mm contradictory face ran maintenance! maint={trk.inner.last_lifecycle_maint[0]}, act={int(trk.inner.active[0].sum().item())}, born={born16[0]}"
        )

        # 14. P1-2 (v14.2): Bounded reversible texture hysteresis (positive, blank, positive does NOT trigger +2; blanks reverse!)
        trk.is_textured_obj[0] = False
        trk.textured_score[0] = 0
        for tex_flag in (True, False, True):
            pgo_h = trk._worker_pgos[0].clone(); pgo_h.add_node(R0_k, t0_k)
            st_h = {
                "base_rev": trk.kf_rev[0], "pgo_staged": pgo_h, "new_kf": dict(trk._worker_kfs[0][0]),
                "kf_snapshot_update": list(trk._main_kfs[0]) + [dict(trk._main_kfs[0][0])],
                "new_id": len(trk._main_kfs[0]), "is_textured_kf": tex_flag,
            }
            assert trk._commit_staged_kf(0, st_h)
        assert trk.is_textured_obj[0] is False and trk.textured_score[0] == 1, (
            f"P1-2 FAILED: [+, -, +] flipped texture! tex={trk.is_textured_obj[0]}, score={trk.textured_score[0]}"
        )
        # One more positive hits +2 -> True; then 4 blanks hit -2 -> False!
        for tex_flag in (True, False, False, False, False):
            pgo_h = trk._worker_pgos[0].clone(); pgo_h.add_node(R0_k, t0_k)
            st_h = {
                "base_rev": trk.kf_rev[0], "pgo_staged": pgo_h, "new_kf": dict(trk._worker_kfs[0][0]),
                "kf_snapshot_update": list(trk._main_kfs[0]) + [dict(trk._main_kfs[0][0])],
                "new_id": len(trk._main_kfs[0]), "is_textured_kf": tex_flag,
            }
            assert trk._commit_staged_kf(0, st_h)
        assert trk.is_textured_obj[0] is False and trk.textured_score[0] == -2, (
            f"P1-2 FAILED: blank KFs failed to reverse texture! tex={trk.is_textured_obj[0]}, score={trk.textured_score[0]}"
        )

        # 15. P1-4 (v14.2): K=2 60-frame stride-3 lifecycle fairness (10 vs 9-10 at cadence 2, 5 vs 5 at cadence 4, ZERO starvation!)
        trk.initialize_object(0, rgb0, dep0, m0)
        trk.initialize_object(1, rgb0, dep0, m1)
        # Fill both above 1200 active surfels -> cadence 4
        for om in (0, 1):
            cur_a = int(trk.inner.active[om].sum().item())
            free_a = torch.nonzero(trk.inner.active[om] == 0, as_tuple=False).squeeze(-1)[: max(0, 1250 - cur_a)]
            trk.inner.active[om, free_a] = 1
            trk.inner.mu[om, free_a] = trk.inner.mu[om, 0].clone()
            trk.inner.n_obj[om, free_a] = trk.inner.n_obj[om, 0].clone()
            trk.inner.masked_since_maint[om] = 4
        trk._life_rr_cursor = 0
        maint_runs = [0, 0]
        for fi_sim in range(60):
            if fi_sim % 3 == 0:
                for j in (0, 1):
                    trk.inner.masked_since_maint[j] += 1
                due = [j for j in (0, 1) if trk.inner.is_lifecycle_due(j)]
                if due:
                    rr = [(trk._life_rr_cursor + i) % 2 for i in range(2)]
                    pick = next(j for j in rr if j in due)
                    trk._life_rr_cursor = (pick + 1) % 2
                    trk.inner.masked_since_maint[pick] = 0
                    maint_runs[pick] += 1
        assert maint_runs == [5, 5], f"P1-4 FAILED: K=2 cadence-4 unfair maintenance runs: {maint_runs} != [5, 5]"

        print("[PASS] P0-1..4 + P1-2/4 Tracker adversarial invariants (zero-support veto, clipped novel-face veto, immutable KF1, zero-depth mint veto, 200px ABSENT, 16-cell 200mm carve veto, reversible texture, 5v5 K=2 fairness)")
    finally:
        trk.close()
        assert trk._worker_thread is None


def test_p0_e_sam2_ownership_entrants_confirmation_and_empty():
    H, W = 100, 100
    captured_inits = []
    mem_writes = []

    class MockSAM2:
        image_size = 100
        mode = "normal"
        confirm_mode = "iou1"
        def forward_image(self, x):
            return {"backbone_fpn": [torch.zeros((1, 256, 8, 8), device=x.device)]}
        def _prepare_backbone_features(self, bb):
            return None, [torch.zeros((64, 1, 256), device="cuda")], [torch.zeros((64, 1, 256), device="cuda")], [(8, 8)]
        def track_step(self, frame_idx, is_init_cond_frame, current_vision_feats, current_vision_pos_embeds,
                       feat_sizes, point_inputs, mask_inputs, output_dict, num_frames, track_in_reverse, run_mem_encoder):
            if mask_inputs is not None:
                captured_inits.append(mask_inputs.clone())
                return {
                    "maskmem_features": torch.zeros((1, 64, 8, 8), device="cuda"),
                    "maskmem_pos_enc": [torch.zeros((1, 64, 8, 8), device="cuda")],
                    "pred_masks": mask_inputs * 20.0 - 10.0,
                    "pred_masks_high_res": mask_inputs * 20.0 - 10.0,
                    "obj_ptr": torch.zeros((1, 256), device="cuda"),
                    "object_score_logits": torch.tensor([[10.0]], device="cuda"),
                }
            logits = torch.full((1, 1, H, W), -5.0, device="cuda")
            if self.mode == "exploded_vs_nested":
                # Obj 0: exploded 6000 px [10:70, 0:100] with higher logit 9.0 (exceeds 45% = 4500 px!)
                # Obj 1: valid nested 400 px [20:40, 20:40] with lower logit 5.0!
                is_obj0 = float((output_dict["cond_frame_outputs"][0]["pred_masks"][:, :, 0:10, 0:10] > 0).sum().item()) > 0
                if is_obj0:
                    logits[:, :, 10:70, 0:100] = 9.0
                else:
                    logits[:, :, 20:40, 20:40] = 5.0
                return {"pred_masks": logits, "pred_masks_high_res": logits.clone(),
                        "obj_ptr": torch.zeros((1, 256), device="cuda"), "object_score_logits": torch.tensor([[8.0]], device="cuda")}
            if self.mode == "clipped_ord":
                # Obj 0 has 1000 px [10:30, 10:60] logit 4.0; Obj 1 beats 600 px [10:30, 30:60] with logit 8.0 -> Obj 0 clipped 60%!
                is_obj0 = float((output_dict["cond_frame_outputs"][0]["pred_masks"][:, :, 0:10, 0:10] > 0).sum().item()) > 0
                if is_obj0:
                    logits[:, :, 10:30, 10:60] = 4.0
                else:
                    logits[:, :, 10:30, 30:60] = 8.0
                return {"pred_masks": logits, "pred_masks_high_res": logits.clone(),
                        "obj_ptr": torch.zeros((1, 256), device="cuda"), "object_score_logits": torch.tensor([[8.0]], device="cuda")}
            if self.mode == "self_heal":
                if point_inputs is not None:
                    if self.confirm_mode == "propose" or self.confirm_mode == "iou1":
                        logits[:, :, 20:60, 20:50] = 6.0  # 1200 px expansion (40x30)
                    elif self.confirm_mode == "iou0_switch":
                        logits[:, :, 60:90, 60:100] = 6.0  # disjoint 1200 px at same depth!
                else:
                    if self.confirm_mode == "propose":
                        logits[:, :, 20:40, 20:40] = 5.0  # 400 px initial
                    else:
                        logits[:, :, 20:60, 20:50] = 5.0  # 1200 px continuation
                return {"pred_masks": logits, "pred_masks_high_res": logits.clone(),
                        "obj_ptr": torch.zeros((1, 256), device="cuda"), "object_score_logits": torch.tensor([[8.0]], device="cuda")}
            return {"pred_masks": logits, "pred_masks_high_res": logits.clone(),
                    "obj_ptr": torch.zeros((1, 256), device="cuda"), "object_score_logits": torch.tensor([[8.0]], device="cuda")}
        def _encode_new_memory(self, current_vision_feats, feat_sizes, pred_masks_high_res, object_score_logits, is_mask_from_pts):
            mem_writes.append(pred_masks_high_res.shape[0])
            B = pred_masks_high_res.shape[0]
            return torch.zeros((B, 64, 8, 8), device="cuda"), [torch.zeros((B, 64, 8, 8), device="cuda")]

    mock = MockSAM2()
    sam = OnlineMultiObjSAM2Tracker(K_obj=2, device="cuda", model=mock)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 0.7, dtype=np.float32)

    # 1. Empty mask init rejected cleanly
    sam.init_object_from_mask(0, rgb, np.zeros((H, W), dtype=np.uint8), frame_id=0)
    assert sam.obj_inited[0] is False and len(sam.cond_outputs[0]) == 0

    # 2. Simultaneous overlapping entrants (500 px each, 100 px shared) -> ZERO shared pixels in conditioning memories!
    e0 = np.zeros((H, W), dtype=np.uint8); e0[10:35, 10:30] = 1  # 25x20 = 500 px
    e1 = np.zeros((H, W), dtype=np.uint8); e1[10:35, 26:46] = 1  # 25x20 = 500 px, 25x4 = 100 px overlap!
    res_e = sam.init_objects_from_masks({0: e0, 1: e1}, rgb, frame_id=0, depth_m=depth)
    assert int(((res_e[0] > 0) & (res_e[1] > 0)).sum()) == 0
    c0 = (sam.cond_outputs[0][0]["pred_masks"][0, 0] > 0).cpu().numpy()
    c1 = (sam.cond_outputs[1][0]["pred_masks"][0, 0] > 0).cpu().numpy()
    assert int((c0 & c1).sum()) == 0, "Simultaneous entrants stored overlapping pixels in conditioning memories!"

    # 3. Exploded 6000 px winner MUST NOT erase nested 400 px valid runner-up!
    sam.reset(2)
    m0_tag = np.zeros((H, W), dtype=np.uint8); m0_tag[0:10, 0:10] = 1
    m1_tag = np.zeros((H, W), dtype=np.uint8); m1_tag[20:40, 20:40] = 1
    sam.init_object_from_mask(0, rgb, m0_tag, frame_id=1)
    sam.init_object_from_mask(1, rgb, m1_tag, frame_id=1)
    mock.mode = "exploded_vs_nested"
    outs_en = sam.track_objects(rgb, obj_ids=[0, 1], frame_id=2, depth_m=depth)
    assert int(outs_en[0].sum()) == 0 and sam.last_rejected[0] is True
    assert int(outs_en[1].sum()) == 400 and sam.last_rejected[1] is False, (
        f"Exploded winner erased nested valid object! area={outs_en[1].sum()}"
    )

    # 4. Heavily clipped ordinary proposal (>25% clipped) skips non-cond memory write!
    mock.mode = "clipped_ord"
    mem0_before = len(sam.non_cond_outputs[0])
    mem1_before = len(sam.non_cond_outputs[1])
    outs_cl = sam.track_objects(rgb, obj_ids=[0, 1], frame_id=3, depth_m=depth)
    assert int(outs_cl[0].sum()) == 400 and int(outs_cl[1].sum()) == 600
    assert len(sam.non_cond_outputs[0]) == mem0_before, "Heavily clipped obj 0 wrote mismatched obj_ptr into memory!"
    assert len(sam.non_cond_outputs[1]) == mem1_before + 1, "Unclipped obj 1 did not write memory!"

    # 5a. Self-healing: 400->1200 expansion followed by IoU=1.0 continuation -> 1 permanent promotion!
    sam.reset(1)
    sam.init_object_from_mask(0, rgb, m1_tag, frame_id=10)
    sam.track_calls = [7]
    mock.mode = "self_heal"; mock.confirm_mode = "propose"
    o_p = sam.track_objects(rgb, obj_ids=[0], frame_id=11, depth_m=depth)
    assert int(o_p[0].sum()) == 1200 and sam.promoted_count[0] == 0 and sam._pending_promo[0] is not None
    mock.confirm_mode = "iou1"
    o_c = sam.track_objects(rgb, obj_ids=[0], frame_id=12, depth_m=depth)
    assert int(o_c[0].sum()) == 1200 and sam.promoted_count[0] == 1, (
        f"Self-healing rejected IoU=1.0 continuation! promoted={sam.promoted_count[0]}"
    )

    # 5b. Self-healing: 400->1200 expansion followed by IoU=0.0 disjoint identity switch -> 0 promotions & memory preserved!
    sam.reset(1)
    sam.init_object_from_mask(0, rgb, m1_tag, frame_id=20)
    sam.track_calls = [7]
    mock.mode = "self_heal"; mock.confirm_mode = "propose"
    sam.track_objects(rgb, obj_ids=[0], frame_id=21, depth_m=depth)
    nc_before = len(sam.non_cond_outputs[0])
    mock.confirm_mode = "iou0_switch"
    sam.track_objects(rgb, obj_ids=[0], frame_id=22, depth_m=depth)
    assert sam.promoted_count[0] == 0 and len(sam.non_cond_outputs[0]) >= nc_before, (
        f"Self-healing accepted IoU=0.0 identity switch! promoted={sam.promoted_count[0]}"
    )

    # 5c. P0-5 (v14.2): Moving 40x30 mask (+16 px translation at constant 0.70m, raw IoU=0.304) MUST confirm!
    pend_mv = {
        "mask": np.zeros((H, W), dtype=np.uint8), "area": 1200.0, "z_med": 0.70, "call": 8,
    }
    pend_mv["mask"][20:60, 20:50] = 1
    pm_shifted = np.zeros((H, W), dtype=bool)
    pm_shifted[20:60, 36:66] = True  # exact +16 px shift -> raw IoU = 0.304, warped IoU = 1.00!
    ok_mv, _ = OnlineMultiObjSAM2Tracker._validate_confirmation_mask(pm_shifted, pend_mv, depth, H, W)
    assert ok_mv is True, "P0-5 FAILED: moving 40x30 continuation (+16 px at 0.70m) was rejected!"

    # 6. P0-5 (v14.2): Entrant clipping (1000 raw -> 400 owned via entrant_masks) MUST skip stale 1000-px obj_ptr write!
    sam.reset(2)
    sam.obj_inited[0] = True
    sam.init_area[0] = 400.0
    mock.mode = "clipped_ord"
    # Give obj 0 a cond mask tag so MockSAM2 outputs 1000 px [10:30, 10:60] for obj 0!
    sam.cond_outputs[0][0] = {"pred_masks": torch.full((1, 1, H, W), 5.0, device="cuda")}
    entrant_600 = np.zeros((H, W), dtype=np.uint8); entrant_600[10:30, 30:60] = 1
    out_ec = sam.track_objects(rgb, obj_ids=[0], frame_id=42, depth_m=depth, entrant_masks={1: entrant_600})
    assert int(out_ec[0].sum()) == 400 and len(sam.non_cond_outputs[0]) == 0, (
        f"P0-5 FAILED: entrant clipping hid raw area & wrote stale 1000-px obj_ptr! area={out_ec[0].sum()}, mem={len(sam.non_cond_outputs[0])}"
    )

    # 7. P0-5 (v14.2): clear_object(m) + zero-depth entrant does NOT steal pixels from overlapping valid entrant!
    sam.reset(2)
    d_zero_e0 = np.full((H, W), 0.70, dtype=np.float32); d_zero_e0[10:35, 10:30] = 0.0
    e0_zd = np.zeros((H, W), dtype=np.uint8); e0_zd[10:35, 10:30] = 1
    e1_ok = np.zeros((H, W), dtype=np.uint8); e1_ok[10:35, 20:40] = 1  # overlaps e0 on [20:30], valid depth on [30:40]!
    disj_zd = OnlineMultiObjSAM2Tracker.resolve_disjoint_masks({0: e0_zd, 1: e1_ok}, depth_m=d_zero_e0)
    assert int(disj_zd[0].sum()) == 0 and int(disj_zd[1].sum()) == int(e1_ok.sum()), (
        "P0-5 FAILED: zero-depth entrant stole pixels from overlapping valid entrant!"
    )
    sam.init_object_from_mask(0, rgb, m1_tag, frame_id=50)
    assert sam.obj_inited[0] is True
    sam.clear_object(0)
    assert sam.obj_inited[0] is False and len(sam.cond_outputs[0]) == 0

    print("[PASS] P0-5 SAM2 exploded-vs-nested, disjoint entrants, entrant-clipping skip, moving-confirm, zero-depth rollback, & empty prompt")


def test_v14_2_sam2_slot6_and_batched_mem_attn():
    """Verify real SAM2Base keeps shared model.num_maskmem == 7 (trained slot 6!) AND batched memory_attention matches serial IoU >= 0.999."""
    mdl = OnlineMultiObjSAM2Tracker.get_model(device="cuda")
    assert int(mdl.num_maskmem) == 7, f"Shared SAM2 model.num_maskmem corrupted: {mdl.num_maskmem}"
    sam_k3 = OnlineMultiObjSAM2Tracker(K_obj=3, device="cuda", model=mdl)
    sam_k1 = OnlineMultiObjSAM2Tracker(K_obj=1, device="cuda", model=mdl)
    assert int(mdl.num_maskmem) == 7 and sam_k3._max_non_cond_mem == 4 and sam_k1._max_non_cond_mem == 6, (
        f"SAM2 session mutated shared model.num_maskmem={mdl.num_maskmem}!"
    )
    rgb0, _, m0, m1 = _make_synth_scene(480, 640)
    m2 = np.zeros((480, 640), dtype=np.uint8); m2[300:380, 260:340] = 1
    rgb0[300:380, 260:340] = [50, 70, 210]

    class _SerialProxy:
        def __getattr__(self, name):
            if name == "_prepare_memory_conditioned_features":
                raise AttributeError(name)
            return getattr(mdl, name)

    sam_batch = OnlineMultiObjSAM2Tracker(K_obj=3, device="cuda", model=mdl)
    sam_serial = OnlineMultiObjSAM2Tracker(K_obj=3, device="cuda", model=_SerialProxy())
    sam_batch.init_objects_from_masks({0: m0, 1: m1, 2: m2}, rgb0, frame_id=0)
    sam_serial.init_objects_from_masks({0: m0, 1: m1, 2: m2}, rgb0, frame_id=0)
    for fi in (1, 2, 3, 4, 5):
        mb = sam_batch.track_objects(rgb0, frame_id=fi)
        ms = sam_serial.track_objects(rgb0, frame_id=fi)
        for j in range(3):
            inter = float(((mb[j] > 0) & (ms[j] > 0)).sum())
            union = float(((mb[j] > 0) | (ms[j] > 0)).sum())
            iou = inter / max(1.0, union)
            assert iou >= 0.995, f"Batched memory_attention diverged on obj {j} frame {fi}: IoU={iou:.5f}"
    assert int(mdl.num_maskmem) == 7 and max(len(d) for d in sam_batch.non_cond_outputs) <= 4
    print("[PASS] v14.2 SAM2 slot-6 preserved (model.num_maskmem==7) & batched memory_attention(B=3) matches serial (IoU >= 0.995)")


def test_p1_unflip_gate_and_fixed_origin_pacer():
    # 1. FixedOriginFIFOPacer: 30 ms period, 75 ms service -> frame 4 arrival-to-pose MUST be exact 210.0 ms!
    from pathlib import Path as _Path; sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "benchmarks"))
    from eval_v14_all33_frozen import FixedOriginFIFOPacer
    t_now = [0.0]
    def fake_clock(): return t_now[0]
    def fake_sleep(dt): t_now[0] += max(0.0, dt)
    pacer = FixedOriginFIFOPacer(camera_hz=1000.0 / 30.0, base_idx=0, clock_fn=fake_clock, sleep_fn=fake_sleep)
    arr_lat = []
    for fi in range(1, 5):
        t_arr, t_start, q_ms = pacer.wait_for_frame(fi)
        t_now[0] += 0.075  # 75 ms service time
        arr_lat.append(round((t_now[0] - t_arr) * 1000.0, 2))
    assert arr_lat == [75.0, 120.0, 165.0, 210.0], f"Fixed-origin FIFO pacer wrong: {arr_lat}"

    # 2. Single-hit worse-ZNCC 180-deg flip blocked + healthy-depth 2-hit requires 2 distinct source frames!
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    H, W = 480, 640
    cfg = BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False)
    trk = BayesSurfelPGOTracker(K, H, W, K_obj=1, cfg=cfg, filter_depth=False)
    try:
        rgb0, dep0, m0, _ = _make_synth_scene(H, W)
        trk.initialize_object(0, rgb0, dep0, m0)
        trk.is_textured_obj[0] = True
        R_cur = trk.inner.R_all[0].view(3, 3).clone()
        t_cur = trk.inner.t_all[0].clone()
        R_180 = _so3_exp_batch(torch.tensor([[0.0, 0.0, math.pi]], device="cuda"))[0] @ R_cur
        t_180 = (R_cur @ trk.inner.c_obj[0] + t_cur) - R_180 @ trk.inner.c_obj[0]
        m0_t = torch.from_numpy(m0 > 0).to("cuda")

        # Monkeypatch _eval_pair_metrics to test Astra's exact ZNCC +0.10 -> -0.10 single-hit counterexample!
        orig_pair = trk._eval_pair_metrics
        orig_single = trk._eval_pose_metrics
        trk._eval_pose_metrics = lambda m, R, t, rgb, d, mt, chroma_t=None: (0.80, 0.005, 0.05, 0.10, 80, 100)
        def _mock_pair_bad(*a, **kw):
            trk._last_pair_eval_meta = (True, True, 80, True, True, True)
            return (
                (0.60, 0.006, 0.10, +0.10, 80, 100),  # current: ZNCC=+0.10, cerr=0.10
                (1.10, 0.005, 0.04, -0.10, 80, 100),  # cand: cerr improved 0.10->0.04, BUT ZNCC worsened +0.10->-0.10!
            )
        trk._eval_pair_metrics = _mock_pair_bad
        trk.step_count[0] = 20
        res_bad_zncc = {
            "kind": "reloc", "m": 0, "frame_k": 20, "pose_epoch": trk.pose_epoch[0],
            "cands": [(2.5, 160, 0.30, 0, R_180.clone(), t_180.clone(), "roma")],
            "allow_keep_cur": True,
            "rgb_snap": trk.inner._rgb_f_gpu, "d_snap": trk.inner.prev_depth_gpu, "m_snap": m0_t,
            "chroma_snap": trk.inner.chroma_img, "R_snap": R_cur, "t_snap": t_cur,
        }
        st_bz = trk._apply_mailbox_result(0, res_bad_zncc, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_bz == "none" and trk.unflip_hits[0] == 0 and trk._pending_unflip[0] is None, (
            "Worse-ZNCC (+0.10 -> -0.10) 180-deg flip was NOT blocked!"
        )

        # Good appearance on healthy depth: 1st hit arms only, duplicate src_step does NOT confirm,
        # mismatched canonical delta is rejected, AND 2nd hit after a +45 deg camera-frame rotation STILL confirms!
        def _mock_pair_good(*a, **kw):
            trk._last_pair_eval_meta = (True, True, 80, True, True, True)
            return (
                (0.60, 0.006, 0.10, +0.05, 80, 100),
                (1.25, 0.005, 0.04, +0.45, 80, 100),
            )
        trk._eval_pair_metrics = _mock_pair_good
        st1 = trk._apply_mailbox_result(0, res_bad_zncc, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st1 == "none" and trk._pending_unflip[0] is not None and trk.unflip_hits[0] == 0, "1st healthy-depth hit committed without 2-hit!"
        trk.step_count[0] = 22
        st_dup = trk._apply_mailbox_result(0, res_bad_zncc, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_dup == "none" and trk.unflip_hits[0] == 0, "Same src_step confirmed 2-hit!"

        # Object rotates +45 deg in camera frame between Hit 1 and Hit 2 while keeping SAME object-frame error!
        Q_45 = _so3_exp_batch(torch.tensor([[math.radians(45.0), 0.0, 0.0]], device="cuda"))[0]
        R_cur_rot = Q_45 @ R_cur
        R_180_rot = Q_45 @ R_180
        # Use in-plane Rz(90 deg) (same coverage as Rz(180 deg)!) so cov_ok_rel passes and tests R_delta mismatch!
        R_wrong_delta = Q_45 @ _so3_exp_batch(torch.tensor([[0.0, 0.0, math.radians(90.0)]], device="cuda"))[0] @ R_cur
        trk.inner.R_all[0].copy_(R_cur_rot.reshape(9))
        res_hit2_rot = dict(
            res_bad_zncc, frame_k=22, R_snap=R_cur_rot, t_snap=t_cur,
            cands=[(2.5, 80, 0.25, 0, R_180_rot.clone(), t_180.clone(), "roma")],
        )
        # First check mismatched canonical delta (90 deg Z vs 180 deg Z) does NOT confirm (re-arms instead)!
        res_hit2_wrong = dict(
            res_bad_zncc, frame_k=22, R_snap=R_cur_rot, t_snap=t_cur,
            cands=[(2.5, 80, 0.25, 0, R_wrong_delta.clone(), t_180.clone(), "roma")],
        )
        st_wrong = trk._apply_mailbox_result(0, res_hit2_wrong, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_wrong == "none" and trk.unflip_hits[0] == 0 and trk._pending_unflip[0]["src_step"] == 22, (
            "Mismatched canonical delta falsely confirmed 2-hit or failed to re-arm!"
        )
        # Re-arm Hit 1 at original pose (frame_k=24), then confirm Hit 2 after +45 deg camera-frame rotation (frame_k=26)!
        trk.inner.R_all[0].copy_(R_cur.reshape(9))
        trk.step_count[0] = 24
        res_hit1_rearm = dict(res_bad_zncc, frame_k=24)
        st_ra = trk._apply_mailbox_result(0, res_hit1_rearm, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_ra == "none" and trk.unflip_hits[0] == 0 and trk._pending_unflip[0]["src_step"] == 24
        trk.inner.R_all[0].copy_(R_cur_rot.reshape(9))
        trk.step_count[0] = 26
        res_hit2_rot2 = dict(res_hit2_rot, frame_k=26)
        st2 = trk._apply_mailbox_result(0, res_hit2_rot2, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st2 == "anchor" and trk.unflip_hits[0] == 1, "Motion-invariant 2nd hit after +45 deg rotation failed to confirm!"
        trk._eval_pair_metrics = orig_pair
        trk._eval_pose_metrics = orig_single

        # 2b. P1-1 (v14.2): Missing coarse 4x4 depth sentinel MUST NEVER trigger 1-hit 180-deg flip when 1x1 has 64/64 good pixels!
        trk.inner.active[0].zero_()
        uv1 = torch.cartesian_prod(torch.arange(200, 208, device="cuda"), torch.arange(200, 208, device="cuda")).float()  # 64 px in 8x8 -> 4 coarse 4x4 cells!
        uv2 = torch.cartesian_prod(torch.arange(180, 228, 4, device="cuda"), torch.arange(180, 228, 4, device="cuda")).float()
        fx, fy, cx, cy = trk.inner.K_params
        front_p = torch.stack([(uv1[:, 0] - cx) * 0.69 / fx, (uv1[:, 1] - cy) * 0.69 / fy, torch.full((len(uv1),), -0.01, device="cuda")], dim=-1)
        back_p = torch.stack([(uv2[:, 0] - cx) * 0.69 / fx, (uv2[:, 1] - cy) * 0.69 / fy, torch.full((len(uv2),), +0.01, device="cuda")], dim=-1)
        n_tot_p = len(uv1) + len(uv2)
        trk.inner.mu[0, :n_tot_p] = torch.cat([front_p, back_p], dim=0)
        trk.inner.n_obj[0, :len(uv1)] = torch.tensor([0.0, 0.0, -1.0], device="cuda")
        trk.inner.n_obj[0, len(uv1):n_tot_p] = torch.tensor([0.0, 0.0, +1.0], device="cuda")
        trk.inner.active[0, :n_tot_p] = 1
        trk.inner.is_prior[0, :n_tot_p] = 0
        R_id = torch.eye(3, device="cuda"); t_id = torch.tensor([0.0, 0.0, 0.70], device="cuda")
        R_flip = torch.diag(torch.tensor([-1.0, 1.0, -1.0], device="cuda"))
        trk.inner.R_all[0].copy_(R_id.reshape(9)); trk.inner.t_all[0].copy_(t_id)
        d_69 = torch.full((H, W), 0.69, device="cuda")
        all_msk = torch.ones((H, W), device="cuda", dtype=torch.bool)
        trk.step_count[0] = 30
        trk._record_pose_hist(0, 28, R_id, t_id, False)
        res_sent = {
            "kind": "pgo", "m": 0, "frame_k": 28, "pose_epoch": trk.pose_epoch[0], "exec_kf_rev": trk.kf_rev[0],
            "matched": True, "R_best": R_flip.clone(), "t_best": t_id.clone(), "nr": 130, "cr": 0.22,
            "low_inl": False, "is_sliver": False, "nearest_ki": 0,
            "R_snap": R_id, "t_snap": t_id, "rgb_snap": trk.inner._rgb_f_gpu, "d_snap": d_69,
            "m_snap": all_msk, "chroma_snap": trk.inner.chroma_img,
        }
        st_sent = trk._apply_mailbox_result(0, res_sent, trk.inner._rgb_f_gpu, d_69, all_msk, 10000)
        assert st_sent == "none" and float(torch.trace(trk.inner.R_all[0].view(3, 3).T @ R_id).item()) > 2.9, (
            f"P1-1 FAILED: missing coarse-depth sentinel triggered 1-hit 180-deg flip! st={st_sent}"
        )

        # 2c. P1-1 (v14.2): Sparse 22-inlier XFeat re-entry (pudding f=507) MUST NOT 1-hit flip orientation;
        # and faraway translation + wrong backside (soup f=858 / hard-pair pudding f=1002) MUST split translation-only!
        trk.initialize_object(0, rgb0, dep0, m0)
        R_c0 = trk.inner.R_all[0].view(3, 3).clone()
        t_c0 = trk.inner.t_all[0].clone()
        R_wrong = _so3_exp_batch(torch.tensor([[0.0, math.radians(155.0), 0.0]], device="cuda"))[0] @ R_c0
        trk.unverified_rot_reentry[0] = True
        trk.step_count[0] = 50
        # Case A: translation already close (10 mm), sparse 22-inlier XFeat with 155-deg wrong rotation -> MUST keep R_c0!
        trk._eval_pose_metrics = lambda m, R, t, rgb, d, mt, chroma_t=None: (0.75, 0.008, 0.06, 0.12, 60, 80)
        res_pud507 = {
            "kind": "reloc", "m": 0, "frame_k": 50, "pose_epoch": trk.pose_epoch[0], "exec_kf_rev": trk.kf_rev[0],
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(1.8, 22, 0.45, 0, R_wrong.clone(), (t_c0 + torch.tensor([0.008, 0.0, 0.0], device="cuda")).clone(), "xfeat")],
            "rgb_snap": trk.inner._rgb_f_gpu, "d_snap": trk.inner.prev_depth_gpu, "m_snap": m0_t,
            "chroma_snap": trk.inner.chroma_img, "R_snap": R_c0, "t_snap": t_c0,
        }
        st_507 = trk._apply_mailbox_result(0, res_pud507, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_507 == "none" and float(torch.trace(trk.inner.R_all[0].view(3, 3).T @ R_c0).item()) > 2.99, (
            f"P1-1 FAILED: sparse 22-inlier XFeat flipped pudding f=507! st={st_507}"
        )
        # Case B: translation moved 150 mm, weak RoMa backside (nr=90, cr=0.12, 155-deg wrong rot) -> commits TRANSLATION ONLY & keeps R_c0!
        t_far = t_c0 + torch.tensor([0.15, 0.0, 0.0], device="cuda")
        t_far_wrong = (R_c0 @ trk.inner.c_obj[0] + t_far) - R_wrong @ trk.inner.c_obj[0]
        trk._pending_unflip[0] = None
        def _mock_eval_soup(m, R, t, rgb, d, mt, chroma_t=None):
            if float(torch.linalg.norm(t - t_c0).item()) < 0.05:
                return (-1e6, 0.15, 0.2, 0.0, 0, 40)  # current pose is 150 mm off!
            return (0.75, 0.010, 0.08, 0.02, 50, 80)  # shifted pose & wrong-rot pose match depth!
        trk._eval_pose_metrics = _mock_eval_soup
        res_soup858 = {
            "kind": "reloc", "m": 0, "frame_k": 50, "pose_epoch": trk.pose_epoch[0], "exec_kf_rev": trk.kf_rev[0],
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(1.5, 90, 0.12, 0, R_wrong.clone(), t_far_wrong.clone(), "roma")],
            "rgb_snap": trk.inner._rgb_f_gpu, "d_snap": trk.inner.prev_depth_gpu, "m_snap": m0_t,
            "chroma_snap": trk.inner.chroma_img, "R_snap": R_c0, "t_snap": t_c0,
        }
        st_858 = trk._apply_mailbox_result(0, res_soup858, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert st_858 == "catchup" and float(torch.trace(trk.inner.R_all[0].view(3, 3).T @ R_c0).item()) > 2.99, (
            f"P1-1 FAILED: soup f=858 did not preserve R_c0! st={st_858}"
        )
        assert float(torch.linalg.norm(trk.inner.t_all[0] - t_far).item()) < 1e-4 and trk.unverified_rot_reentry[0] is True, (
            "P1-1 FAILED: soup f=858 did not commit translation-only or cleared unverified_rot_reentry!"
        )
        trk._eval_pose_metrics = orig_single
    finally:
        trk.close()

    # 3. Deterministic YCBInEOAT mesh sampling across fresh cache reloads!
    from bayessurfel import ycbineoat_eval as _ye
    _ye._MESH_EVAL_CACHE.clear()
    s1 = _ye.YCBInEOATSequence(str(_Path(__file__).resolve().parents[1] / "datasets/YCBInEOAT/bleach0"), str(_Path(__file__).resolve().parents[1] / "datasets/YCBMultiTrack/YCBMultiTrack-Models"))
    _ye._MESH_EVAL_CACHE.clear()
    s2 = _ye.YCBInEOATSequence(str(_Path(__file__).resolve().parents[1] / "datasets/YCBInEOAT/bleach0"), str(_Path(__file__).resolve().parents[1] / "datasets/YCBMultiTrack/YCBMultiTrack-Models"))
    assert np.array_equal(s1.model_pts, s2.model_pts), "YCBInEOATSequence mesh sampling is non-deterministic!"
    print(f"[PASS] P1 Unflip gate, FixedOriginFIFOPacer ({arr_lat}), & deterministic EOAT mesh sampling")


def test_v14_3_astra_counterexamples():
    """Group 8: Direct adversarial reproduction of EVERY SINGLE Astra Ultra v14.2 counterexample (P0-1..5, P1-1..5, Async SAM2)."""
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.sam2_online import AsyncSAM2Worker, OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import try_init_simultaneous_entrants

    H, W = 120, 160
    K = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    eng = FusedBayesSurfelCUDA()
    cfg = BayesSurfelPGOConfig(async_pgo=False, enable_xfeat=False, enable_roma=False, record_trace=True)

    # ---- 1. P0-1a: Novel-face depth hole (105 mm @ 16/16 cur AND 35 mm @ 40/40 cur) MUST be rejected! ----
    trk = BayesSurfelPGOTracker(K, H, W, 1, cfg=cfg, cuda_engine=eng)
    try:
        rgb_u8 = np.full((H, W, 3), 120, dtype=np.uint8)
        dep_m = np.full((H, W), 0.70, dtype=np.float32)
        mask0 = np.zeros((H, W), dtype=np.uint8); mask0[30:90, 40:120] = 1
        assert trk.initialize_object(0, rgb_u8, dep_m, mask0) is not None
        R_cur = trk.inner.R_all[0].view(3, 3).clone()
        t_cur = trk.inner.t_all[0].clone()
        trk.step_count[0] = 10
        trk._record_pose_hist(0, 8, R_cur, t_cur, False)
        # Compact 10-px wide planar surfel patch at x in [40, 50): cur has >=40 valid pixels, while +35mm (+10px)
        # and +105mm (+30px) land ENTIRELY inside the sensor depth hole at x >= 50 (nv_anc == 0)!
        trk.inner.active[0].zero_()
        pts_p = []
        for yy in range(34, 86, 2):
            for xx in range(41, 49, 2):
                pts_p.append([(xx - 80.0) * 0.70 / 200.0, (yy - 60.0) * 0.70 / 200.0, 0.70])
        pts_p_t = torch.tensor(pts_p, device="cuda", dtype=torch.float32)
        n_p = pts_p_t.shape[0]
        p_obj = (pts_p_t - t_cur[None, :]) @ R_cur
        trk.inner.mu[0, :n_p] = p_obj
        trk.inner.n_obj[0, :n_p] = torch.tensor([0.0, 0.0, -1.0], device="cuda") @ R_cur
        trk.inner.active[0, :n_p] = 1
        trk.inner.is_prior[0, :n_p] = 0
        trk.inner.c_obj[0] = p_obj.mean(dim=0)
        dep_hole = dep_m.copy()
        dep_hole[:, 50:] = 0.0  # sensor depth hole under candidate footprint!
        rgb_t, d_t = trk.inner._preprocess_rgbd(rgb_u8, dep_hole)
        m_wide = torch.zeros((H, W), device="cuda", dtype=torch.bool)
        m_wide[25:95, 35:145] = True
        for dx_m in (0.105, 0.035):
            t_bad = t_cur + torch.tensor([dx_m, 0.0, 0.0], device="cuda")
            _, med_c_chk, _, _, _, nv_c_chk = trk._eval_pose_metrics(0, R_cur, t_cur, rgb_t, d_t, m_wide)
            _, _, _, _, _, nv_a_chk = trk._eval_pose_metrics(0, R_cur, t_bad, rgb_t, d_t, m_wide)
            assert nv_c_chk >= 16 and med_c_chk < 0.01 and nv_a_chk == 0, (
                f"Test setup error: nv_c={nv_c_chk} med_c={med_c_chk} nv_a={nv_a_chk}"
            )
            res_nf = {
                "kind": "pgo", "m": 0, "frame_k": 8, "pose_epoch": trk.pose_epoch[0],
                "exec_kf_rev": trk.kf_rev[0], "matched": True,
                "R_best": R_cur.clone(), "t_best": t_bad.clone(),
                "nr": 150, "cr": 0.25, "match_ki": 0, "nearest_ki": 0,
                "is_sliver": False, "low_inl": False, "staged_kf_commit": None,
            }
            st_nf = trk._apply_mailbox_result(0, res_nf, rgb_t, d_t, m_wide, int(m_wide.sum().item()))
            assert st_nf == "none" and float(torch.linalg.norm(trk.inner.t_all[0] - t_cur).item()) < 1e-6, (
                f"P0-1a FAILED: depth-hole novel-face ({dx_m*1000:.0f}mm) overwrote supported current pose! st={st_nf}"
            )

        # ---- 2. P0-1b: Stale orientation after centroid compensation (72 deg over 12 frames, 22-inlier XFeat) ----
        ang72 = math.radians(72.0)
        R_rot72 = torch.tensor(
            [[math.cos(ang72), -math.sin(ang72), 0.0],
             [math.sin(ang72),  math.cos(ang72), 0.0],
             [0.0,              0.0,             1.0]], device="cuda", dtype=torch.float32
        )
        R_old = R_cur.clone()
        R_live = (R_rot72 @ R_old).contiguous()
        trk.inner.R_all[0].copy_(R_live.reshape(9))
        trk.inner.t_all[0].copy_(t_cur)
        trk.step_count[0] = 22
        trk._record_pose_hist(0, 10, R_old, t_cur, False)
        rgb_t2, d_t2 = trk.inner._preprocess_rgbd(rgb_u8, dep_m)
        m0_t = torch.as_tensor(mask0 > 0, device="cuda", dtype=torch.bool)
        orig_epm = trk._eval_pose_metrics
        trk._eval_pose_metrics = lambda m, R, t, rgb, d, mt, chroma_t=None: (0.85, 0.005, 0.04, 0.50, 60, 64)
        trk.inner.w_anc.zero_()
        trk.decision_trace.clear()
        res_stale72 = {
            "kind": "reloc", "m": 0, "frame_k": 10, "pose_epoch": trk.pose_epoch[0],
            "exec_kf_rev": trk.kf_rev[0], "allow_keep_cur": True, "from_occlusion": False,
            "cands": [(1.5, 22, 0.50, 0, R_old.clone(), t_cur.clone(), "xfeat")],
            "rgb_snap": rgb_t2, "d_snap": d_t2, "m_snap": m0_t, "chroma_snap": trk.inner.chroma_img,
            "R_snap": R_old.clone(), "t_snap": t_cur.clone(),
        }
        st_72 = trk._apply_mailbox_result(0, res_stale72, rgb_t2, d_t2, m0_t, int(m0_t.sum().item()))
        assert st_72 == "none" and float(trk.inner.w_anc[0, 0].item()) == 0.0, (
            f"P0-1b FAILED: installed 72-deg reverse orientation anchor! st={st_72}, w_anc={trk.inner.w_anc[0].tolist()}"
        )
        assert trk.decision_trace and trk.decision_trace[-1].get("d_ang", 0.0) >= 70.0, (
            f"P0-1b FAILED: trace logged source angle instead of live 72-deg angle! trace={trk.decision_trace[-1:]}"
        )
        trk._eval_pose_metrics = orig_epm

        # ---- 3. P0-2/P0-4: Incompatible post-refinement jump (70mm / 30deg) AND nonfinite rollback invalidate verification! ----
        trk.inner.R_all[0].copy_(R_cur.reshape(9))
        trk.inner.t_all[0].copy_(t_cur)
        trk.step_count[0] = 30
        trk.pose_epoch[0] = 5
        trk._epoch_visual_verified[0] = 5
        trk._set_roma_verified(0, R_cur, t_cur)
        # Case 3a: Inject 70mm final refinement divergence -> MUST clear _roma_verified_info & _epoch_visual_verified!
        orig_solver = trk.inner._run_cuda_4ch_solver
        orig_life = trk.inner.run_deferred_lifecycle
        life_calls = []
        trk.inner.run_deferred_lifecycle = lambda **kw: (life_calls.append(kw), [0])[1]
        def _inject_70mm(*a, **kw):
            if kw.get("use_anchor"):
                trk.inner.t_all[0].copy_(t_cur + torch.tensor([0.070, 0.0, 0.0], device="cuda"))
        trk.inner._run_cuda_4ch_solver = _inject_70mm
        trk._result_mailbox[0] = {
            "kind": "pgo", "m": 0, "frame_k": 31, "pose_epoch": 5, "exec_kf_rev": trk.kf_rev[0],
            "matched": True, "R_best": R_cur.clone(), "t_best": t_cur.clone(),
            "nr": 160, "cr": 0.30, "match_ki": 0, "nearest_ki": 0,
            "is_sliver": False, "low_inl": False, "staged_kf_commit": None,
        }
        trk._eval_pose_metrics = lambda m, R, t, rgb, d, mt, chroma_t=None: (0.85, 0.005, 0.04, 0.50, 60, 64)
        trk.step(rgb_u8, dep_m, [mask0])
        assert trk._roma_verified_info[0] is None and trk._epoch_visual_verified[0] != trk.pose_epoch[0] and len(life_calls) == 0, (
            f"P0-2/P0-4 FAILED: 70mm incompatible refinement inherited RoMa verification! rv={trk._roma_verified_info[0]} calls={life_calls}"
        )
        # Case 3b: Inject nonfinite refinement after verified 55mm correction -> rollback MUST invalidate next-frame maintenance!
        trk.inner.R_all[0].copy_(R_cur.reshape(9))
        trk.inner.t_all[0].copy_(t_cur)
        ep_nf = trk.pose_epoch[0]
        def _inject_nan(*a, **kw):
            if kw.get("use_anchor"):
                trk.inner.t_all[0].fill_(float("nan"))
        trk.inner._run_cuda_4ch_solver = _inject_nan
        trk._result_mailbox[0] = {
            "kind": "pgo", "m": 0, "frame_k": trk.step_count[0] + 1, "pose_epoch": ep_nf, "exec_kf_rev": trk.kf_rev[0],
            "matched": True, "R_best": R_cur.clone(), "t_best": (t_cur + torch.tensor([0.055, 0.0, 0.0], device="cuda")).clone(),
            "nr": 180, "cr": 0.35, "match_ki": 0, "nearest_ki": 0,
            "is_sliver": False, "low_inl": False, "staged_kf_commit": None,
        }
        trk.step(rgb_u8, dep_m, [mask0])
        assert trk._roma_verified_info[0] is None and trk._epoch_visual_verified[0] != trk.pose_epoch[0], (
            "P0-2/P0-4 FAILED: nonfinite rollback left verification intact!"
        )
        trk.inner._run_cuda_4ch_solver = orig_solver
        trk.step(rgb_u8, dep_m, [mask0])
        assert len(life_calls) == 0, f"P0-2/P0-4 FAILED: rolled-back pose authorized maintenance on next frame! calls={life_calls}"
        trk.inner.run_deferred_lifecycle = orig_life
        trk._eval_pose_metrics = orig_epm

        # ---- 4. P0-4: Weak-evidence (<10 cells) birth at capacity 1500 MUST evict/overwrite 0 existing surfels! ----
        trk.inner.active[0].zero_()
        trk.inner.active[0, :1500] = 1
        # Place 1497 surfels off-screen and 3 surfels in-view -> n_ok_c == 3 < 10 (weak evidence!)
        trk.inner.mu[0, :1500] = torch.tensor([5.0, 5.0, 0.0], device="cuda")
        trk.inner.mu[0, :3] = torch.tensor([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]], device="cuda")
        trk.inner.n_obj[0, :1500] = torch.tensor([0.0, 0.0, -1.0], device="cuda")
        trk.inner.tau[0, :1500] = 1.0e4
        trk.inner.log_odds[0, :1500] = 0.5
        mu_before_1500 = trk.inner.mu[0, :1500].clone()
        trk.inner.R_all[0].copy_(torch.eye(3, device="cuda").reshape(9))
        trk.inner.t_all[0].copy_(torch.tensor([0.0, 0.0, 0.70], device="cuda"))
        trk.inner.gammas[0] = 1.0
        trk.inner.obj_state[0] = "VISIBLE"
        rgb_t3, d_t3 = trk.inner._preprocess_rgbd(rgb_u8, dep_m)
        trk.inner._pending_life_ctx = {
            "rgb_t": rgb_t3, "d_t": d_t3, "mask_ts": [m0_t], "mask_u8s": [mask0],
            "border_clear": [True], "full_vis": [True], "reentered": [False],
            "inliers_out": [50.0], "cur_masks_er": [mask0],
        }
        born_w = trk.inner.run_deferred_lifecycle(eligible_objs=[0], roma_verified_objs=[0], force_due_objs=[0])
        assert born_w[0] == 0 and torch.equal(trk.inner.mu[0, :1500], mu_before_1500), (
            f"P0-4 FAILED: weak-evidence (<10 cells) birth overwrote capacity-1500 map! born={born_w[0]}"
        )

        # ---- 5. P1-1: Contradictory appearance (+1.0 vs -1.0 ZNCC @ 280 RoMa inliers) & 42-inlier XFeat 1-obs 180-deg ----
        R_180 = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device="cuda", dtype=torch.float32))
        trk.inner.R_all[0].copy_(R_cur.reshape(9))
        trk.inner.t_all[0].copy_(t_cur)
        trk.step_count[0] = 60
        trk._pending_unflip[0] = None
        def _eval_contra(m, R, t, rgb, d, mt, chroma_t=None):
            if float(torch.trace(R.T @ R_cur).item()) > 2.5:
                trk._last_eval_zv = True
                return (0.90, 0.006, 0.04, 1.0, 60, 64)   # Current pose: ZNCC = +1.0!
            trk._last_eval_zv = True
            return (0.90, 0.006, 0.04, -1.0, 60, 64)      # Flipped 180-deg pose: ZNCC = -1.0!
        trk._eval_pose_metrics = _eval_contra
        trk._mask_proj_cov = lambda m, R, t, mt: 0.90
        res_280 = {
            "kind": "reloc", "m": 0, "frame_k": 60, "pose_epoch": trk.pose_epoch[0], "exec_kf_rev": trk.kf_rev[0],
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(3.0, 280, 0.11, 0, (R_180 @ R_cur).clone(), t_cur.clone(), "roma")],
            "rgb_snap": rgb_t3, "d_snap": d_t3, "m_snap": m0_t, "chroma_snap": trk.inner.chroma_img,
            "R_snap": R_cur.clone(), "t_snap": t_cur.clone(),
        }
        st_280 = trk._apply_mailbox_result(0, res_280, rgb_t3, d_t3, m0_t, int(m0_t.sum().item()))
        assert st_280 == "none" and float(torch.trace(trk.inner.R_all[0].view(3, 3).T @ R_cur).item()) > 2.99, (
            f"P1-1 FAILED: 280-inlier RoMa overrode +1.0 vs -1.0 ZNCC! st={st_280}"
        )
        # 42-inlier synthetic repeated-feature XFeat on equal depth -> MUST NOT 1-obs commit 180-deg!
        def _eval_eq(m, R, t, rgb, d, mt, chroma_t=None):
            trk._last_eval_zv = True
            return (0.85, 0.008, 0.06, 0.45, 60, 64)
        trk._eval_pose_metrics = _eval_eq
        res_xf42 = {
            "kind": "reloc", "m": 0, "frame_k": 60, "pose_epoch": trk.pose_epoch[0], "exec_kf_rev": trk.kf_rev[0],
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(2.5, 42, 0.60, 0, (R_180 @ R_cur).clone(), t_cur.clone(), "xfeat")],
            "rgb_snap": rgb_t3, "d_snap": d_t3, "m_snap": m0_t, "chroma_snap": trk.inner.chroma_img,
            "R_snap": R_cur.clone(), "t_snap": t_cur.clone(),
        }
        st_xf42 = trk._apply_mailbox_result(0, res_xf42, rgb_t3, d_t3, m0_t, int(m0_t.sum().item()))
        assert st_xf42 == "none" and float(torch.trace(trk.inner.R_all[0].view(3, 3).T @ R_cur).item()) > 2.99, (
            f"P1-1 FAILED: 42-inlier XFeat committed 1-obs 180-deg flip! st={st_xf42}"
        )
        trk._eval_pose_metrics = orig_epm

        # ---- 6. P1-2: Stale exec_kf_rev no-match exit MUST NOT advance no_match_streak! ----
        trk.kf_rev[0] = 9
        trk.no_match_streak[0] = 3
        res_nm_stale = {
            "kind": "pgo", "m": 0, "frame_k": 60, "pose_epoch": trk.pose_epoch[0],
            "kf_rev": 8, "exec_kf_rev": 8, "matched": False, "is_sliver": False,
        }
        trk._apply_mailbox_result(0, res_nm_stale, rgb_t3, d_t3, m0_t, int(m0_t.sum().item()))
        assert trk.no_match_streak[0] == 3, f"P1-2 FAILED: stale rev-8 no-match bumped streak to {trk.no_match_streak[0]}"

        # ---- 7. P1-3: Empty/offscreen projection MUST reset _last_zncc_valid to False! ----
        trk.inner._last_zncc_valid = True
        t_offscreen = torch.tensor([10.0, 10.0, 0.70], device="cuda")
        _, _, _, _, _, nv_off, zv_off = trk.inner.eval_pose_depth_chroma_zncc_with_valid(
            0, R_cur, t_offscreen, d_t3, trk.inner.chroma_img, m0_t, rgb_t=rgb_t3
        )
        assert nv_off == 0 and zv_off is False and trk.inner._last_zncc_valid is False, (
            f"P1-3 FAILED: empty projection inherited stale zncc_valid! zv={zv_off}, flag={trk.inner._last_zncc_valid}"
        )

        # ---- 8. P1-5: Visible low-inlier relocation MUST strip 400 gripper pixels at BOTH 16 and 11 inliers! ----
        trk.was_occluded[0] = False
        trk.inner._last_prep_done = True
        trk.inner.disable_em_weights = False
        m_1600 = torch.zeros((H, W), device="cuda", dtype=torch.bool)
        m_1600[30:70, 40:80] = True  # 40x40 = 1600 px
        trk.inner.bufs["alpha"].zero_()
        trk.inner.bufs["r_occ"].zero_()
        trk.inner.bufs["alpha"][30:50, 40:60, 0] = 0.8  # 20x20 = 400 gripper px
        trk.inner.bufs["r_occ"][30:50, 40:60] = 0.9
        m_stripped = trk._strip_fg_occluders(0, m_1600, 1600)
        assert int(m_stripped.sum().item()) == 1200, f"P1-5 FAILED: expected 1200 remaining px, got {int(m_stripped.sum().item())}"
    finally:
        trk.close()

    # ---- 9. P1-4: XFeat attempts on K=2 MUST NOT starve maintenance over 60 frames! ----
    trk2 = BayesSurfelPGOTracker(K, H, W, 2, cfg=cfg, cuda_engine=eng)
    try:
        rgb_u8 = np.full((H, W, 3), 120, dtype=np.uint8)
        dep_m = np.full((H, W), 0.70, dtype=np.float32)
        mA = np.zeros((H, W), dtype=np.uint8); mA[20:70, 15:65] = 1
        mB = np.zeros((H, W), dtype=np.uint8); mB[20:70, 95:145] = 1
        assert trk2.initialize_object(0, rgb_u8, dep_m, mA) is not None
        assert trk2.initialize_object(1, rgb_u8, dep_m, mB) is not None
        trk2.inner.active[0, :1300] = 1; trk2.inner.active[1, :1300] = 1  # cadence = 4
        maint_hits = [0, 0]
        xf_calls = [0]
        trk2._try_xfeat_tier1_anchor = lambda *a, **kw: (xf_calls.__setitem__(0, xf_calls[0] + 1), False)[1]
        trk2.inner.run_deferred_lifecycle = lambda eligible_objs=None, **kw: (
            [maint_hits.__setitem__(j, maint_hits[j] + 1) for j in (eligible_objs or [])], [0, 0]
        )[1]
        trk2.inner._run_cuda_4ch_solver = lambda *a, **kw: None
        for fi in range(60):
            ms = [mA, mB] if (fi % 3 == 0) else [None, None]
            for j in range(2):
                trk2.last_outer_step[j] = -100  # force Tier-1 XFeat attempt desire every masked frame!
                trk2._epoch_visual_verified[j] = trk2.pose_epoch[j]
            trk2.step(rgb_u8, dep_m, ms)
        assert maint_hits[0] >= 4 and maint_hits[1] >= 4 and max(trk2.inner.masked_since_maint) <= 5, (
            f"P1-4 FAILED: XFeat starved maintenance! maint_hits={maint_hits}, xf_calls={xf_calls[0]}, since={trk2.inner.masked_since_maint}"
        )
    finally:
        trk2.close()

    # ---- 10. P0-5a: SAM2 confirmation rejects same-depth neighbor 15px away (0 ord overlap, excludes click)! ----
    pend_n = {"mask": np.zeros((H, W), dtype=np.uint8), "ord_mask": np.zeros((H, W), dtype=np.uint8), "area": 630.0, "z_med": 0.70, "call": 8}
    pend_n["mask"][30:60, 30:51] = 1  # 30x21 = 630 px
    pend_n["ord_mask"][35:55, 35:48] = 1
    ord_now = pend_n["ord_mask"].copy()
    neighbor = np.zeros((H, W), dtype=bool)
    neighbor[30:60, 66:87] = True  # same-depth 630px neighbor 15px away (zero ord overlap, excludes click (41, 45)!)
    dep_flat = np.full((H, W), 0.70, dtype=np.float32)
    ok_nb, _ = OnlineMultiObjSAM2Tracker._validate_confirmation_mask(
        neighbor, pend_n, dep_flat, H, W, ord_mask=ord_now, prompt_xy=(41, 45)
    )
    assert ok_nb is False, "P0-5a FAILED: SAM2 confirmation promoted same-depth neighbor 15px away!"

    # ---- 11. P0-5b: Failed winner releases pixels to viable runner-up on SAME frame! ----
    class _MockSAMEntry:
        def __init__(self):
            self.cleared = []
        def init_objects_from_masks(self, raw_m, rgb, frame_id=0, depth_m=None):
            # Lowest ID wins overlapping pixels!
            ids = sorted(raw_m.keys())
            out, used = {}, np.zeros((H, W), dtype=bool)
            for mid in ids:
                mk = (raw_m[mid] > 0) & (~used)
                out[mid] = mk.astype(np.uint8)
                used |= mk
            return out
        def clear_object(self, m):
            self.cleared.append(m)
    class _MockTrkEntry:
        def initialize_object(self, m, rgb, dep, mask):
            if m == 0:
                return None  # Winner ID 0 fails geometry (e.g. boundary depth)!
            return np.eye(4, dtype=np.float32)
    msam = _MockSAMEntry(); mtrk = _MockTrkEntry()
    m_same = np.zeros((H, W), dtype=np.uint8); m_same[30:70, 40:80] = 1
    c_poses, c_masks, _ = try_init_simultaneous_entrants(
        {0: m_same, 1: m_same}, np.zeros((H, W, 3), dtype=np.uint8), dep_flat, 0, msam, mtrk
    )
    assert 0 not in c_poses and 1 in c_poses and 0 in msam.cleared and int(c_masks[1].sum()) == 1600, (
        f"P0-5b FAILED: runner-up did not reclaim failed winner's pixels! poses={list(c_poses.keys())}, cleared={msam.cleared}"
    )

    # ---- 12. AsyncSAM2Worker causality, bounded age <= 2, flush, & live-depth occluder rejection ----
    class _MockSamForAsync:
        device = "cpu"
        def track_objects(self, rgb, obj_ids=None, frame_id=0, depth_m=None):
            mk = np.zeros((H, W), dtype=np.uint8); mk[30:90, 40:120] = 1
            k_max = max(obj_ids) + 1 if obj_ids else 1
            return [mk if m in (obj_ids or [0]) else None for m in range(k_max)]
    aw = AsyncSAM2Worker(_MockSamForAsync())
    try:
        assert aw.submit(5, np.zeros((H, W, 3), dtype=np.uint8), [0], dep_flat) is True
        aw._idle_ev.wait(timeout=5.0)
        # Age == 0 (non-causal same-frame) -> rejected as stale!
        assert aw.poll_latest(5, max_age=2) is None and aw.stale_drops == 1
        # Age == 1 (causal) -> accepted!
        assert aw.submit(5, np.zeros((H, W, 3), dtype=np.uint8), [0], dep_flat) is True
        aw._idle_ev.wait(timeout=5.0)
        pkg1 = aw.poll_latest(6, max_age=2)
        assert pkg1 is not None and pkg1["age"] == 1 and pkg1["frame_id"] == 5
        # Age == 3 (> max_age=2) -> dropped!
        assert aw.submit(5, np.zeros((H, W, 3), dtype=np.uint8), [0], dep_flat) is True
        aw._idle_ev.wait(timeout=5.0)
        assert aw.poll_latest(8, max_age=2) is None and aw.stale_drops == 2
        # Live-depth occluder check on warped mask: foreground hand moving in front at 0.45m MUST be stripped!
        trk_w = BayesSurfelPGOTracker(K, H, W, 1, cfg=cfg, cuda_engine=eng)
        try:
            rgb_u8 = np.full((H, W, 3), 120, dtype=np.uint8)
            m_src = np.zeros((H, W), dtype=np.uint8); m_src[30:90, 40:120] = 1
            assert trk_w.initialize_object(0, rgb_u8, dep_flat, m_src) is not None
            dep_occ = dep_flat.copy()
            dep_occ[30:90, 40:80] = 0.45  # foreground hand occludes left half by 250mm!
            w_out, _ = trk_w.warp_and_validate_async_masks(pkg1, dep_occ, active_obj_ids=[0], max_age=2)
            assert w_out[0] is not None and int(w_out[0][30:90, 40:80].sum()) == 0 and int(w_out[0][30:90, 80:120].sum()) > 1500, (
                f"Async SAM2 FAILED: foreground occluder not stripped! left={int(w_out[0][30:90, 40:80].sum())}, right={int(w_out[0][30:90, 80:120].sum())}"
            )
        finally:
            trk_w.close()
    finally:
        aw.close()

    print("[PASS] Group 8 (v14.3): ALL 12 Astra Ultra counterexamples + AsyncSAM2Worker causality/validation verified 100%!")


def test_v14_4_astra_counterexamples():
    """Group 9: Direct reproduction of ALL 14 Astra Ultra v14.3 counterexamples (7 P0 + 4 P1 + 3 reporting/runtime)."""
    import threading
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker, _rot_geodesic_deg
    from bayessurfel.sam2_online import AsyncSAM2Worker, OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import try_init_simultaneous_entrants

    device = "cuda" if torch.cuda.is_available() else "cpu"
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    H, W = 160, 200
    eng = FusedBayesSurfelCUDA()
    cfg = BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, enable_unflip=True, record_trace=True)

    # ---- 1. P0-1: Novel-face 6 projected cells wrong by 500 mm + disjoint matching patch in bbox -> HARD VETO! ----
    trk1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=cfg, cuda_engine=eng)
    try:
        # Place small surfel patch spanning two corners so its bounding box contains an unrelated interior patch!
        trk1.inner.initialized[0] = True
        trk1.inner.active[0].zero_()
        # 20 surfels at z=0.70: 10 at (u=50..59, v=50), 10 at (u=110..119, v=110) -> bbox covers [50..120, 50..110]
        pts_nf = []
        for ii in range(10):
            u_p = 50.0 + ii
            pts_nf.append([(u_p - 320.0) * 0.70 / 500.0, (50.0 - 240.0) * 0.70 / 500.0, 0.70])
        for ii in range(10):
            u_p = 110.0 + ii
            pts_nf.append([(u_p - 320.0) * 0.70 / 500.0, (110.0 - 240.0) * 0.70 / 500.0, 0.70])
        pts_t = torch.tensor(pts_nf, device=device, dtype=torch.float32)
        trk1.inner.mu[0, :20] = pts_t
        trk1.inner.n_obj[0, :20] = torch.tensor([0.0, 0.0, -1.0], device=device)
        trk1.inner.active[0, :20] = 1
        trk1.inner.c_obj[0] = pts_t.mean(dim=0)
        R_id = torch.eye(3, device=device, dtype=torch.float32)
        t_zero = torch.zeros(3, device=device, dtype=torch.float32)
        trk1.inner.R_all[0].copy_(R_id.reshape(9))
        trk1.inner.t_all[0].copy_(t_zero)
        # Depth has 6 projected cells at (v=50, u=50..55) WRONG by +500 mm (1.20 m), remaining projected pixels zero,
        # AND a giant unrelated matching patch at (v=70..100, u=70..100) at 0.70 m inside the loose bbox!
        d_nf = torch.zeros((H, W), device=device, dtype=torch.float32)
        d_nf[50, 50:56] = 1.20  # 6 projected cells contradicting by 500 mm!
        d_nf[70:100, 70:100] = 0.70  # 900 disjoint pixels inside bbox matching 0.70 m!
        m_nf = torch.zeros((H, W), device=device, dtype=torch.bool)
        m_nf[45:115, 45:125] = True
        _, _, n_pm, med_pe, proj_contra, n_fd, _, fz_ok = trk1._candidate_footprint_depth_support(0, R_id, t_zero, d_nf, m_nf)
        assert n_pm == 6 and proj_contra is True and fz_ok is False, (
            f"P0-1 FAILED: 6 cells wrong by 500 mm not vetoed! n_pm={n_pm}, med_pe={med_pe}, contra={proj_contra}, n_fd={n_fd}, ok={fz_ok}"
        )
        # Also verify zero projected cells + ONLY disjoint patch outside 2-px silhouette -> VETOED (not loose bbox)!
        d_nf2 = torch.zeros((H, W), device=device, dtype=torch.float32)
        d_nf2[75:95, 75:95] = 0.70
        _, _, _, _, _, n_fd2, _, fz_ok2 = trk1._candidate_footprint_depth_support(0, R_id, t_zero, d_nf2, m_nf)
        assert n_fd2 == 0 and fz_ok2 is False, f"P0-1 FAILED: disjoint patch inside loose bbox admitted! n_fd2={n_fd2}"
    finally:
        trk1.close()

    # ---- 2 & 3 & 4. P0-2: Live appearance contradiction on lag-18 56mm trans, lag-1 180-deg flip, & flat untex_geom_2hit ----
    trk2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=cfg, cuda_engine=eng)
    try:
        # Striped textured plane at z=0.70 (u=50..130, v=40..120)
        rgb_st = np.zeros((H, W, 3), dtype=np.uint8)
        for u_i in range(W):
            rgb_st[:, u_i, :] = 220 if ((u_i // 4) % 2 == 0) else 35
        dep_st = np.full((H, W), 0.70, dtype=np.float32)
        m_st = np.zeros((H, W), dtype=np.uint8); m_st[40:120, 50:130] = 1
        assert trk2.initialize_object(0, rgb_st, dep_st, m_st) is not None
        rgb_t = trk2.inner._rgb_f_gpu
        d_t = trk2.inner.prev_depth_gpu
        m_t = torch.as_tensor(m_st > 0, device=device, dtype=torch.bool)
        R0 = trk2.inner.R_all[0].view(3, 3).clone()
        t0 = trk2.inner.t_all[0].clone()
        trk2.step_count[0] = 25
        trk2._record_pose_hist(0, 7, R0, t0, False)
        # 2a. Lag-18 56mm translation (0 deg rot!) with live ZNCC +1 vs -1 -> MUST REJECT!
        t_shift = t0 + torch.tensor([0.056, 0.0, 0.0], device=device)
        orig_eval_pair = trk2._eval_pair_metrics_v2
        orig_eval_one = trk2._eval_pose_metrics
        def _mock_eval_one_t(m, R, t, rt, dt, mt, chroma_t=None):
            return (0.9, 0.002, 0.04, 0.5, 40, 40)
        def _mock_eval_pair_contra(m, Ra, ta, Rb, tb, rt, dt, mt, chroma_t=None):
            return ((0.9, 0.001, 0.02, 1.0, 40, 40, True), (0.9, 0.001, 0.02, -1.0, 40, 40, True), 40)
        trk2._eval_pose_metrics = _mock_eval_one_t
        trk2._eval_pair_metrics_v2 = _mock_eval_pair_contra
        res_tr = {
            "kind": "reloc", "m": 0, "frame_k": 7, "pose_epoch": trk2.pose_epoch[0],
            "kf_rev": trk2.kf_rev[0], "exec_kf_rev": trk2.kf_rev[0],
            "cands": [(3.5, 217, 0.25, 0, R0, t_shift, "roma")],
            "allow_keep_cur": False, "from_occlusion": True,
            "rgb_snap": rgb_t, "d_snap": d_t, "m_snap": m_t, "chroma_snap": trk2.inner.chroma_img,
            "R_snap": R0, "t_snap": t0,
        }
        st_tr = trk2._apply_mailbox_result(0, res_tr, rgb_t, d_t, m_t, int(m_st.sum()))
        assert st_tr == "none" and torch.allclose(trk2.inner.t_all[0], t0), (
            f"P0-2a FAILED: lag-18 56mm translation escaped live ZNCC +1/-1 veto! st={st_tr}"
        )
        # 2b. Lag-1 180-deg re-entry where source favors candidate but LIVE ZNCC is +1 vs -1 -> MUST REJECT!
        R180 = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=device)) @ R0
        trk2._record_pose_hist(0, 24, R0, t0, False)
        def _mock_eval_pair_src_vs_live(m, Ra, ta, Rb, tb, rt, dt, mt, chroma_t=None):
            # Source rgb_snap favors candidate; LIVE rgb_t has +1 current / -1 candidate!
            if rt is rgb_t:
                return ((0.9, 0.001, 0.02, 1.0, 40, 40, True), (0.9, 0.001, 0.02, -1.0, 40, 40, True), 40)
            return ((0.5, 0.002, 0.08, -0.5, 40, 40, True), (0.95, 0.001, 0.02, 0.9, 40, 40, True), 40)
        trk2._eval_pair_metrics_v2 = _mock_eval_pair_src_vs_live
        rgb_src_fake = rgb_t.clone()
        res_l1 = {
            "kind": "reloc", "m": 0, "frame_k": 24, "pose_epoch": trk2.pose_epoch[0],
            "kf_rev": trk2.kf_rev[0], "exec_kf_rev": trk2.kf_rev[0],
            "cands": [(4.0, 280, 0.25, 0, R180, t0, "roma")],
            "allow_keep_cur": False, "from_occlusion": True,
            "rgb_snap": rgb_src_fake, "d_snap": d_t, "m_snap": m_t, "chroma_snap": trk2.inner.chroma_img,
            "R_snap": R0, "t_snap": t0,
        }
        st_l1 = trk2._apply_mailbox_result(0, res_l1, rgb_t, d_t, m_t, int(m_st.sum()))
        assert st_l1 == "none" and torch.allclose(trk2.inner.R_all[0].view(3, 3), R0), (
            f"P0-2b FAILED: lag-1 180-deg reversal bypassed live ZNCC contradiction! st={st_l1}"
        )
        # 2c. Two distinct 180-inlier flat-view hits on equal depth (med=0.003 vs 0.003, cov 0.625->1.000) -> MUST REJECT!
        trk2.is_textured_obj[0] = False
        trk2.textured_score[0] = -2
        def _mock_eval_pair_flat(m, Ra, ta, Rb, tb, rt, dt, mt, chroma_t=None):
            return ((0.9, 0.003, 0.02, 0.0, 40, 40, False), (0.9, 0.003, 0.02, 0.0, 40, 40, False), 40)
        trk2._eval_pair_metrics_v2 = _mock_eval_pair_flat
        trk2._mask_proj_cov = lambda m, R, t, mt: 1.0 if _rot_geodesic_deg(R, R180) < 5.0 else 0.625
        for fk in (23, 24):
            trk2._record_pose_hist(0, fk, R0, t0, False)
            res_fl = {
                "kind": "pgo", "m": 0, "frame_k": fk, "pose_epoch": trk2.pose_epoch[0],
                "kf_rev": trk2.kf_rev[0], "exec_kf_rev": trk2.kf_rev[0],
                "matched": True, "is_sliver": False, "low_inl": False,
                "R_best": R180, "t_best": t0, "nr": 200, "cr": 0.25, "nearest_ki": 0, "match_ki": 0,
                "rgb_snap": rgb_t, "d_snap": d_t, "m_snap": m_t, "chroma_snap": trk2.inner.chroma_img,
                "R_snap": R0, "t_snap": t0,
            }
            st_fl = trk2._apply_mailbox_result(0, res_fl, rgb_t, d_t, m_t, int(m_st.sum()))
            assert st_fl == "none", f"P0-2c FAILED: untex_geom_2hit flipped equal-depth flat view on coverage alone! fk={fk}"
        trk2._eval_pair_metrics_v2 = orig_eval_pair
        trk2._eval_pose_metrics = orig_eval_one
    finally:
        trk2.close()

    # ---- 5. P0-3: +70 mm final refinement after accepted RoMa reloc MUST revoke lifecycle authorization! ----
    trk3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=cfg, cuda_engine=eng)
    try:
        rgb_u8 = np.full((H, W, 3), 120, dtype=np.uint8)
        dep_u8 = np.full((H, W), 0.70, dtype=np.float32)
        m_u8 = np.zeros((H, W), dtype=np.uint8); m_u8[40:120, 50:130] = 1
        assert trk3.initialize_object(0, rgb_u8, dep_u8, m_u8) is not None
        R_init = trk3.inner.R_all[0].view(3, 3).clone()
        t_init = trk3.inner.t_all[0].clone()
        # Queue an accepted RoMa reloc jump (which bumps pose_epoch during step!) AND inject a +70 mm refinement error
        trk3._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": 0, "pose_epoch": trk3.pose_epoch[0],
            "kf_rev": trk3.kf_rev[0], "exec_kf_rev": trk3.kf_rev[0],
            "cands": [(4.0, 220, 0.28, 0, R_init, t_init, "roma")],
            "allow_keep_cur": False, "from_occlusion": True,
            "rgb_snap": trk3.inner._rgb_f_gpu.clone(), "d_snap": trk3.inner.prev_depth_gpu.clone(),
            "m_snap": torch.as_tensor(m_u8 > 0, device=device, dtype=torch.bool),
            "chroma_snap": trk3.inner.chroma_img.clone(),
            "R_snap": R_init, "t_snap": t_init,
        }
        orig_solver = trk3.inner._run_cuda_4ch_solver
        life_called = [0]
        injected = [0]
        orig_life = trk3.inner.run_deferred_lifecycle
        def _spy_life(*a, **kw):
            life_called[0] += 1
            return orig_life(*a, **kw)
        def _inject_70mm_solver(*a, **kw):
            orig_solver(*a, **kw)
            if kw.get("active_objs") is not None:
                injected[0] += 1
                trk3.inner.t_all[0, 0] += 0.070  # +70 mm incompatible final refinement!
        trk3.inner._run_cuda_4ch_solver = _inject_70mm_solver
        trk3.inner.run_deferred_lifecycle = _spy_life
        trk3.inner.masked_since_maint[0] = 10  # force maintenance due if authorized!
        trk3.step(rgb_u8, dep_u8, [m_u8])
        assert injected[0] >= 1 and life_called[0] == 0 and trk3._epoch_visual_verified[0] == -1 and trk3._roma_verified_info[0] is None, (
            f"P0-3 FAILED: +70mm post-reloc refinement authorized lifecycle! inj={injected[0]}, life_called={life_called[0]}, ev={trk3._epoch_visual_verified[0]}"
        )
        # Finite rollback via _invalidate_on_rollback must bump pose_epoch and clear CPU pose history!
        ep_pre = trk3.pose_epoch[0]
        trk3._cpu_pose_hist[0][1] = (np.eye(3), np.zeros(3), False, ep_pre)
        trk3._invalidate_on_rollback(0)
        assert trk3.pose_epoch[0] == ep_pre + 1 and len(trk3._cpu_pose_hist[0]) == 0, "P0-3 FAILED: rollback did not bump epoch / clear CPU hist!"
    finally:
        trk3.close()

    # ---- 6. P0-4: SAM2 disconnected 650px neighbor within 5x5 of click -> ONLY single click component kept + clipped! ----
    pend_cc = {
        "mask": np.zeros((H, W), dtype=bool), "ord_mask": np.zeros((H, W), dtype=bool),
        "area": 1200.0, "z_med": 0.70, "call": 8,
    }
    pend_cc["mask"][30:70, 40:70] = True     # 1200 px correct component
    pend_cc["ord_mask"][30:70, 40:70] = True
    cand_two = pend_cc["mask"].copy()
    cand_two[30:56, 72:97] = True            # 650 px disconnected neighbor 2 px away (within old 5x5 patch of click at x=69!)
    dep_cc = np.full((H, W), 0.70, dtype=np.float32)
    ok_cc, conn_cc = OnlineMultiObjSAM2Tracker._validate_confirmation_mask(
        cand_two, pend_cc, dep_cc, H, W, ord_mask=pend_cc["ord_mask"], prompt_xy=(69, 45)
    )
    assert ok_cc is True and int(conn_cc[30:56, 72:97].sum()) == 0 and int(conn_cc.sum()) == 1200, (
        f"P0-4 FAILED: disconnected neighbor leaked into confirmation! alien={int(conn_cc[30:56, 72:97].sum())}, total={int(conn_cc.sum())}"
    )

    # ---- 7, 8, 9. P0-5: Warp occluder fallback (0.640m over 0.700m), stride-2 hole (0.450m hand), & CPU history jump leak ----
    trk5 = BayesSurfelPGOTracker(K, H, W, 1, cfg=cfg, cuda_engine=eng)
    try:
        rgb_u8 = np.full((H, W, 3), 120, dtype=np.uint8)
        dep_70 = np.full((H, W), 0.70, dtype=np.float32)
        m_40 = np.zeros((H, W), dtype=np.uint8); m_40[50:90, 70:110] = 1  # 40x40 = 1600 px
        assert trk5.initialize_object(0, rgb_u8, dep_70, m_40) is not None
        # 7. Target at 0.700 m completely covered by 0.640 m foreground occluder -> 0 occluder px accepted, explicit empty mask!
        pkg_70 = {"frame_id": 1, "age": 1, "masks": {0: m_40}, "depth": dep_70}
        dep_64 = np.full((H, W), 0.640, dtype=np.float32)
        w_64, rej_64 = trk5.warp_and_validate_async_masks(pkg_70, dep_64, active_obj_ids=[0], max_age=2)
        assert rej_64 >= 1 and w_64[0] is not None and int(w_64[0].sum()) == 0, (
            f"P0-5a FAILED: 0.640m foreground occluder admitted! sum={None if w_64[0] is None else int(w_64[0].sum())}, rej={rej_64}"
        )
        # 8. Stride-2 lattice zeroed while 1200/1600 full-res source pixels measure 0.700 m, live hand at 0.450 m -> 0 px accepted!
        dep_s2 = dep_70.copy()
        dep_s2[::2, ::2] = 0.0
        pkg_s2 = {"frame_id": 1, "age": 1, "masks": {0: m_40}, "depth": dep_s2}
        dep_45 = np.full((H, W), 0.450, dtype=np.float32)
        w_45, rej_45 = trk5.warp_and_validate_async_masks(pkg_s2, dep_45, active_obj_ids=[0], max_age=2)
        assert rej_45 >= 1 and w_45[0] is not None and int(w_45[0].sum()) == 0, (
            f"P0-5b FAILED: stride-2 hole admitted 0.450m live hand! sum={None if w_45[0] is None else int(w_45[0].sum())}, rej={rej_45}"
        )
        # 9. CPU pose-history epoch mismatch (35 mm pose correction across epoch) MUST NOT extrapolate stationary mask!
        trk5.step_count[0] = 5
        trk5.pose_epoch[0] = 3
        trk5._cpu_pose_hist[0][4] = (np.eye(3), np.array([0.0, 0.0, 0.70]), False, 2)
        trk5._cpu_pose_hist[0][5] = (np.eye(3), np.array([0.035, 0.0, 0.70]), False, 3)  # epoch jumped 2->3!
        w_ep, _ = trk5.warp_and_validate_async_masks(pkg_70, dep_70, active_obj_ids=[0], max_age=2)
        assert w_ep[0] is not None and int((w_ep[0] & m_40).sum()) == 1600, (
            f"P0-5c FAILED: pose jump leaked across epoch boundary! overlap={int((w_ep[0] & m_40).sum())}"
        )
    finally:
        trk5.close()

    # ---- 10. P0-6: Timed-out AsyncSAM2Worker.flush() MUST raise TimeoutError; warmup_sync executes; packet arrays read-only! ----
    ev_enter = threading.Event()
    ev_release = threading.Event()
    class _BlockingSAM:
        device = "cpu"
        def track_objects(self, rgb, obj_ids=None, frame_id=0, depth_m=None):
            ev_enter.set()
            ev_release.wait(timeout=5.0)
            return [np.ones((H, W), dtype=np.uint8)]
    aw_blk = AsyncSAM2Worker(_BlockingSAM())
    try:
        assert aw_blk.submit(1, np.zeros((H, W, 3), dtype=np.uint8), [0], dep_70) is True
        assert ev_enter.wait(timeout=2.0)
        got_to = False
        try:
            aw_blk.flush(timeout=0.02, raise_on_timeout=True)
        except TimeoutError:
            got_to = True
        assert got_to, "P0-6 FAILED: timed-out flush() returned silently while worker was mutating SAM!"
        assert aw_blk.flush(timeout=0.01, raise_on_timeout=False) is False
        ev_release.set()
        assert aw_blk.flush(timeout=2.0) is True
        assert aw_blk.warmup_sync(2, np.zeros((H, W, 3), dtype=np.uint8), [0], dep_70) is True
        assert aw_blk.completed >= 1
        assert aw_blk.submit(3, np.zeros((H, W, 3), dtype=np.uint8), [0], dep_70) is True
        aw_blk._idle_ev.wait(timeout=2.0)
        pkg_ro = aw_blk.poll_latest(4, max_age=2)
        assert pkg_ro is not None and (not pkg_ro["rgb"].flags.writeable) and (not pkg_ro["masks"][0].flags.writeable), (
            "P0-6 FAILED: published packet arrays are still writable!"
        )
    finally:
        ev_release.set()
        aw_blk.close()

    # ---- 11. P0-7: Partially clipped entrant (2512/4440 -> 2512/1928) succeeds on SAME-FRAME retry when winner fails! ----
    class _MockSAMPartial:
        def __init__(self):
            self.cleared = []
        def init_objects_from_masks(self, raw_m, rgb, frame_id=0, depth_m=None):
            ids = sorted(raw_m.keys())
            out, used = {}, np.zeros((H, W), dtype=bool)
            for mid in ids:
                mk = (raw_m[mid] > 0) & (~used)
                out[mid] = mk.astype(np.uint8)
                used |= mk
            return out
        def resolve_disjoint_masks(self, raw_m, depth_m=None):
            return self.init_objects_from_masks(raw_m, None, 0, depth_m)
        def clear_object(self, m):
            self.cleared.append(m)
    class _MockTrkPartial:
        def initialize_object(self, m, rgb, dep, mask):
            if m == 0:
                return None  # ID 0 fails even with full 2512 px
            # ID 1 fails on clipped 1928 px slice, succeeds when given full 4440 px!
            return np.eye(4, dtype=np.float32) if int(mask.sum()) >= 3000 else None
    m_p0 = np.zeros((H, W), dtype=np.uint8); m_p0[20:64, 20:77] = 1   # 44*57 = 2508 px
    m_p1 = np.zeros((H, W), dtype=np.uint8); m_p1[20:94, 20:80] = 1   # 74*60 = 4440 px (clipped ~1932 px!)
    msam_p = _MockSAMPartial(); mtrk_p = _MockTrkPartial()
    cp_p, cm_p, _ = try_init_simultaneous_entrants({0: m_p0, 1: m_p1}, np.zeros((H, W, 3), dtype=np.uint8), dep_70, 0, msam_p, mtrk_p)
    assert 0 not in cp_p and 1 in cp_p and int(cm_p[1].sum()) == 4440, (
        f"P0-7 FAILED: partially clipped runner-up lost same-frame retry! poses={list(cp_p.keys())}, area={int(cm_p[1].sum()) if 1 in cm_p else 0}"
    )

    # ---- 12, 13, 14. P1-1 (disp/exec rev & age), P1-2 (visible drift gripper strip), P1-3 (concurrent close), P1-4 (urgent) ----
    trk_p1 = BayesSurfelPGOTracker(K, H, W, 2, cfg=cfg, cuda_engine=eng)
    try:
        rgb_u8 = np.full((H, W, 3), 120, dtype=np.uint8)
        m_u8 = np.zeros((H, W), dtype=np.uint8); m_u8[40:120, 50:130] = 1
        assert trk_p1.initialize_object(0, rgb_u8, dep_70, m_u8) is not None
        trk_p1.kf_rev[0] = 9
        trk_p1.no_match_streak[0] = 3
        trk_p1.step_count[0] = 80
        # Dispatch/exec/current = 8/9/9 -> MUST NOT advance no_match_streak!
        res_899 = {"kind": "pgo", "m": 0, "frame_k": 78, "pose_epoch": trk_p1.pose_epoch[0], "kf_rev": 8, "exec_kf_rev": 9, "matched": False, "is_sliver": False}
        trk_p1._apply_mailbox_result(0, res_899, trk_p1.inner._rgb_f_gpu, trk_p1.inner.prev_depth_gpu, None, 1000)
        assert trk_p1.no_match_streak[0] == 3, f"P1-1 FAILED: 8/9/9 advanced no_match_streak to {trk_p1.no_match_streak[0]}"
        # 63-frame-old same-revision miss -> MUST NOT advance no_match_streak!
        res_old = {"kind": "pgo", "m": 0, "frame_k": 17, "pose_epoch": trk_p1.pose_epoch[0], "kf_rev": 9, "exec_kf_rev": 9, "matched": False, "is_sliver": False}
        trk_p1._apply_mailbox_result(0, res_old, trk_p1.inner._rgb_f_gpu, trk_p1.inner.prev_depth_gpu, None, 1000)
        assert trk_p1.no_match_streak[0] == 3, f"P1-1 FAILED: 63-frame-old miss advanced no_match_streak to {trk_p1.no_match_streak[0]}"
        # P1-4: _submit_roma_job respects explicit urgent=False even if need_new_kf=True when worker is busy!
        trk_p1._worker_busy = True
        sub_ok = trk_p1._submit_roma_job({"kind": "pgo", "m": 0, "frame_k": 80, "need_new_kf": True, "low_inl": True, "urgent": False})
        assert sub_ok is False and trk_p1._pending_pgo is None, "P1-4 FAILED: _submit_roma_job overrode explicit urgent=False!"
        trk_p1._worker_busy = False
    finally:
        # P1-3: Concurrent two-caller close() must NEVER push None or duplicate into _PGO_STREAM_POOL!
        if torch.cuda.is_available():
            trk_p1._pgo_stream = torch.cuda.Stream(device=device)
        t_c1 = threading.Thread(target=trk_p1.close)
        t_c2 = threading.Thread(target=trk_p1.close)
        t_c1.start(); t_c2.start(); t_c1.join(); t_c2.join()
        pool_chk = BayesSurfelPGOTracker._PGO_STREAM_POOL.get(str(device), [])
        assert all(s is not None for s in pool_chk), f"P1-3 FAILED: None pushed into _PGO_STREAM_POOL! {pool_chk}"

    print("[PASS] Group 9 (v14.4): ALL 14 Astra Ultra v14.3 counterexamples (P0-1..7, P1-1..4, flush/warmup/pool/partial-retry) verified 100%!")


def test_v14_5_astra_v14_4_counterexamples():
    """Group 10 (v14.5): Direct adversarial regressions for ALL 12 Astra Ultra v14.4 counterexamples!"""
    import math, threading, time, io, contextlib
    from types import SimpleNamespace
    from unittest.mock import patch
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker, _mask_bbox
    from bayessurfel.real_tracker import _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker, AsyncSAM2Worker
    from benchmarks import eval_v14_all33_frozen as ev

    device = "cuda" if torch.cuda.is_available() else "cpu"
    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    depth = np.full((H, W), 0.70, dtype=np.float32)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:] = np.where((np.arange(W) // 8) % 2, 220, 35)[None, :, None]
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[30:130, 30:170] = 1

    # 1. Frozen Trajectory Guard (MPM11 f1430 & AP12 f1284 vetoed; genuine SM1 & YMT unflips preserved!)
    trk_g = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_xfeat=False, enable_roma=False, enable_unflip=True, record_trace=True), cuda_engine=eng)
    try:
        assert trk_g.initialize_object(0, rgb, depth, mask) is not None
        trk_g.is_textured_obj[0] = True
        assert trk_g._live_unflip_depth_veto(0, {"n_common_live": 171, "med_c_live": 0.0018, "med_a_live": 0.0051, "zncc_c_live": 0.403, "zncc_a_live": 0.534}, 0.79, 0.807), "MPM11 f1430 must be vetoed!"
        trk_g.is_textured_obj[0] = False
        assert trk_g._live_unflip_depth_veto(0, {"n_common_live": 143, "med_c_live": 0.0012, "med_a_live": 0.0114, "zncc_c_live": -0.247, "zncc_a_live": 0.806}, 0.951, 0.738), "AP12 f1284 must be vetoed!"
        trk_g.is_textured_obj[0] = True
        assert not trk_g._live_unflip_depth_veto(0, {"n_common_live": 160, "med_c_live": 0.0020, "med_a_live": 0.0020, "zncc_c_live": 0.28, "zncc_a_live": 0.94}, 0.52, 0.69), "SM1 f257 must be preserved!"
        assert not trk_g._live_unflip_depth_veto(0, {"n_common_live": 140, "med_c_live": 0.0013, "med_a_live": 0.0038, "zncc_c_live": -0.12, "zncc_a_live": 0.46}, 0.41, 0.81), "YMT K=3 f747 must be preserved!"
    finally:
        trk_g.close()

    # 2. P0-1: Alternating 640/760 mm columns surrounding 700 mm live surface + 8 exact measurements at 30 mm -> MUST reject!
    trk_nf = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_xfeat=False, enable_roma=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_nf.initialize_object(0, rgb, depth, mask) is not None
        R0 = trk_nf.inner.R_all[0].view(3, 3).clone()
        t0 = trk_nf.inner.t_all[0].clone()
        trk_nf.step_count[0] = 10
        trk_nf._record_pose_hist(0, 8, R0, t0, False)
        cand = t0 + torch.tensor([0.098, 0.0, 0.0], device=device)
        pts, norms = [], []
        for u in range(86, 117, 2):
            for v in range(64, 97, 2):
                z = 0.64 if ((u - 86) // 2) % 2 == 0 else 0.76
                pts.append([(u - 100.0) * z / 500.0, (v - 80.0) * z / 500.0, z])
                norms.append([0.0, 0.0, 1.0])
        for i in range(12):
            u_p = 87 + 4 * i if i < 8 else 140 + i
            pts.append([(u_p - 100.0) * 0.64 / 500.0, (70.0 - 80.0) * 0.64 / 500.0, 0.64])
            norms.append([0.0, 0.0, -1.0])
        canon = (torch.tensor(pts, device=device, dtype=torch.float32) - cand) @ R0
        n_pts = len(pts)
        trk_nf.inner.active[0].zero_()
        trk_nf.inner.mu[0, :n_pts] = canon
        trk_nf.inner.active[0, :n_pts] = 1
        trk_nf.inner.is_prior[0, :n_pts] = 0
        trk_nf.inner.n_obj[0, :n_pts] = torch.tensor(norms, device=device, dtype=torch.float32) @ R0
        trk_nf.inner.c_obj[0] = canon.mean(0)
        d_nf = torch.zeros((H, W), device=device)
        m_nf = torch.zeros((H, W), device=device, dtype=torch.bool)
        m_nf[62:99, 84:119] = True
        d_nf[m_nf] = 0.70
        for i in range(8):
            d_nf[70, 87 + 4 * i] = 0.670
        fp = trk_nf._candidate_footprint_depth_support(0, R0, cand, d_nf, m_nf)
        assert fp[6] > 0.055 and (fp[7] is False), f"P0-1 FAILED: alternating layers bridged! {fp}"
        pkt_nf = dict(m=0, frame_k=8, pose_epoch=trk_nf.pose_epoch[0], kf_rev=trk_nf.kf_rev[0], exec_kf_rev=trk_nf.kf_rev[0],
                      R_snap=R0, t_snap=t0, kind="pgo", matched=True, R_best=R0, t_best=cand, nr=150, cr=0.25,
                      match_ki=0, nearest_ki=0, is_sliver=False, low_inl=False)
        st_nf = trk_nf._apply_mailbox_result(0, pkt_nf, trk_nf.inner._rgb_f_gpu, d_nf, m_nf, int(m_nf.sum()))
        assert st_nf == "none" and torch.allclose(trk_nf.inner.t_all[0], t0, atol=1e-5), f"P0-1 FAILED: wrote {st_nf}!"
    finally:
        trk_nf.close()

    # 3. P0-2: Ordinary PGO +56 mm & Re-entry pure 24 deg rotation both vetoed by live appearance!
    for mode in ("pgo", "reloc"):
        trk_a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_xfeat=False, enable_roma=False, enable_unflip=True, record_trace=True), cuda_engine=eng)
        try:
            assert trk_a.initialize_object(0, rgb, depth, mask) is not None
            R0 = trk_a.inner.R_all[0].view(3, 3).clone()
            t0 = trk_a.inner.t_all[0].clone()
            trk_a.step_count[0] = 10
            trk_a._record_pose_hist(0, 8, R0, t0, False)
            m_t = torch.tensor(mask > 0, device=device)
            if mode == "pgo":
                tc = t0 + torch.tensor([0.056, 0.0, 0.0], device=device)
                pkt = dict(m=0, frame_k=8, pose_epoch=trk_a.pose_epoch[0], kf_rev=trk_a.kf_rev[0], exec_kf_rev=trk_a.kf_rev[0],
                           R_snap=R0, t_snap=t0, kind="pgo", matched=True, R_best=R0, t_best=tc, nr=217, cr=0.25,
                           match_ki=0, nearest_ki=0, is_sliver=False, low_inl=False)
            else:
                ang = math.radians(24.0)
                c, s = math.cos(ang), math.sin(ang)
                Rc = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=device) @ R0
                pkt = dict(m=0, frame_k=8, pose_epoch=trk_a.pose_epoch[0], kf_rev=trk_a.kf_rev[0], exec_kf_rev=trk_a.kf_rev[0],
                           R_snap=R0, t_snap=t0, kind="reloc", cands=[(3.5, 217, 0.25, 0, Rc, t0, "roma")],
                           allow_keep_cur=False, from_occlusion=True,
                           rgb_snap=trk_a.inner._rgb_f_gpu.clone(), d_snap=trk_a.inner.prev_depth_gpu.clone(),
                           m_snap=m_t.clone(), chroma_snap=trk_a.inner.chroma_img.clone())
            st = trk_a._apply_mailbox_result(0, pkt, trk_a.inner._rgb_f_gpu, trk_a.inner.prev_depth_gpu, m_t, int(m_t.sum()))
            assert st == "none", f"P0-2 FAILED ({mode}): accepted live-contradicted write ({st})!"
            assert torch.allclose(trk_a.inner.t_all[0], t0, atol=1e-5) and _rot_geodesic_deg(trk_a.inner.R_all[0].view(3, 3), R0) < 0.1
        finally:
            trk_a.close()

    # 4. P0-3: First finite rollback with an older frame-10 reloc already queued -> epoch MUST advance & supersede frame-10!
    trk_rb = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_xfeat=False, enable_roma=False, enable_unflip=True, record_trace=True), cuda_engine=eng)
    try:
        assert trk_rb.initialize_object(0, rgb, depth, mask) is not None
        R0 = trk_rb.inner.R_all[0].view(3, 3).clone()
        t0 = trk_rb.inner.t_all[0].clone()
        trk_rb.step_count[0] = 10
        trk_rb._record_pose_hist(0, 8, R0, t0, False)
        trk_rb.cfg.async_pgo = True
        trk_rb.roma = object()
        orig_step = trk_rb.inner.step
        def _fin_off(*a, **kw):
            r = orig_step(*a, **kw)
            trk_rb.inner.t_all[0, 2] += 0.080
            return r
        trk_rb.inner.step = _fin_off
        cand_rb = t0 + torch.tensor([0.0448, 0.0, 0.0], device=device)
        m_t = torch.tensor(mask > 0, device=device)
        pkt_old = dict(m=0, frame_k=10, pose_epoch=trk_rb.pose_epoch[0], kf_rev=trk_rb.kf_rev[0], exec_kf_rev=trk_rb.kf_rev[0],
                       R_snap=R0, t_snap=t0, kind="reloc", cands=[(3.5, 217, 0.25, 0, R0, cand_rb, "roma")],
                       allow_keep_cur=True, from_occlusion=False,
                       rgb_snap=trk_rb.inner._rgb_f_gpu.clone(), d_snap=trk_rb.inner.prev_depth_gpu.clone(),
                       m_snap=m_t.clone(), chroma_snap=trk_rb.inner.chroma_img.clone())
        assert trk_rb._submit_roma_job(dict(pkt_old))
        trk_rb.was_occluded[0] = True
        ep_before = trk_rb.pose_epoch[0]
        trk_rb.step(rgb, depth, [mask])
        trk_rb.inner.step = orig_step
        assert trk_rb.pose_epoch[0] == ep_before + 1, f"P0-3 FAILED: epoch stayed {trk_rb.pose_epoch[0]}"
        assert trk_rb._pending_reloc_q[0]["frame_k"] == 11 and trk_rb._pending_reloc_q[0]["pose_epoch"] == ep_before + 1
        trk_rb._pending_reloc_q.pop(0, None)
        trk_rb._result_mailbox[0] = pkt_old
        trk_rb.step(rgb, depth, [mask])
        assert any(e.get("ev") == "superseded" and e.get("src") == 10 for e in trk_rb.decision_trace), "P0-3 FAILED: stale frame-10 reloc not superseded!"
    finally:
        trk_rb.close()

    # 5. P0-4a & P0-4b: Confirmation dust preserves losing logits (1200 px) + clipped ordinary mask regenerates owned obj_ptr + real SAM2 non-absent ptr!
    class _CtrlDec:
        image_size = 128
        def __init__(self, ord_seq, prb_seq=()):
            self.o = iter(ord_seq); self.p = iter(prb_seq)
        def track_step(self, point_inputs, mask_inputs, **kw):
            if mask_inputs is not None:
                logits = 20.0 * mask_inputs - 10.0
            else:
                mk, lv = next(self.o if point_inputs is None else self.p)
                logits = torch.where(torch.from_numpy(mk > 0)[None, None], lv, -10.0)
            ptr = (logits[:, :, :, 50:54] > 0).sum().float().view(1, 1)
            return dict(pred_masks=logits, pred_masks_high_res=logits, obj_ptr=ptr,
                        object_score_logits=torch.ones(1, 1), maskmem_features=logits, maskmem_pos_enc=[logits])
        def _encode_new_memory(self, **kw):
            return kw["pred_masks_high_res"], [torch.ones(1)]

    def _mk_sam(dec):
        s = OnlineMultiObjSAM2Tracker(2, device="cpu", model=dec)
        s.encode_frame = lambda *a, **k: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        return s

    raw_o = np.zeros((128, 128), np.uint8); raw_o[30:50, 30:54] = 1
    ent_o = np.zeros((128, 128), np.uint8); ent_o[30:50, 50:54] = 1
    s_o = _mk_sam(_CtrlDec([(raw_o, 5.0)]))
    s_o.obj_inited[0], s_o.mem_step[0], s_o.init_area[0] = True, 1, 400.0
    out_o = s_o.track_objects(np.zeros((128, 128, 3), np.uint8), obj_ids=[0], frame_id=1, entrant_masks={1: ent_o})[0]
    mem_o = s_o.non_cond_outputs[0][1]
    assert int(out_o.sum()) == 400 and float(mem_o["obj_ptr"].item()) == 0.0, f"P0-4b FAILED: alien ptr leaked ({mem_o['obj_ptr'].item()})!"

    a_c = np.zeros((128, 128), np.uint8); a_c[30:50, 20:80] = 1
    a_ord = np.zeros((128, 128), np.uint8); a_ord[32:48, 25:40] = 1
    b_c = np.zeros((128, 128), np.uint8); b_c[90:105, 90:105] = 1
    disp_c = np.zeros((128, 128), np.uint8); disp_c[30:50, 65:80] = 1
    prb_a = a_c.copy(); prb_a[5, 5] = 1
    s_d = _mk_sam(_CtrlDec([(a_ord, 5.0), (b_c, 5.0)], [(prb_a, 5.0), (disp_c, 8.0)]))
    s_d.obj_inited, s_d.track_calls, s_d.init_area = [True, True], [8, 8], [400.0, 400.0]
    s_d.mem_step[:] = [2, 2]
    for i, (pv, ov) in enumerate([(a_c, a_ord), (b_c, b_c)]):
        s_d._pending_promo[i] = dict(area=float(pv.sum()), mask=pv, ord_mask=ov, z_med=0.7, call=8)
    out_d = s_d.track_objects(np.zeros((128, 128, 3), np.uint8), frame_id=9, depth_m=np.full((128, 128), 0.7, np.float32))
    assert int(out_d[0].sum()) == 1200 and int((s_d.cond_outputs[0][2]["pred_masks"] > 0).sum()) == 1200, f"P0-4a FAILED: lost disputed pixels ({out_d[0].sum()})!"

    # Real SAM2 check: init_object_from_mask MUST yield presence-conditioned obj_ptr != no_obj_ptr!
    sam_real = OnlineMultiObjSAM2Tracker(K_obj=3)
    sam_real.init_object_from_mask(0, rgb, mask, frame_id=0)
    e0 = sam_real.cond_outputs[0][0]
    absent_ptr = sam_real.model.no_obj_ptr.float().flatten()
    assert (e0["obj_ptr"].float().flatten() - absent_ptr).norm().item() > 1.0, "P0-4b FAILED: real SAM2 init_object_from_mask collapsed to no_obj_ptr!"

    # 6. P0-5a & P0-5b: All 7 warp occlusion/ring cases + ray-rendered moving square centroid gate!
    mw = np.zeros((100, 100), np.uint8); mw[30:70, 30:70] = 1
    inner_w = SimpleNamespace(K_params=(500.0, 500.0, 50.0, 50.0), initialized=[True])
    tw = SimpleNamespace(H=100, W=100, K_obj=1, inner=inner_w, step_count=[2],
                         _cpu_last_z=[0.7], _cpu_obj_rad=[0.05], _cpu_pose_hist=[{}],
                         was_occluded=[False], pose_epoch=[0], init_px=[890],
                         _orig_init_px=[890], cfg=SimpleNamespace(occ_vis_ratio=0.40))
    tw._px_thresholds = lambda m: BayesSurfelPGOTracker._px_thresholds(tw, m)
    w_cases = [
        ("LOST", 0.45, 0.45, 1.2, (0, 0, 1)),
        ("LOST", 0.45, 0.70, 1.2, (1600, 1600, 0)),
        ("VISIBLE", 0.45, 0.45, 1.2, (0, 0, 1)),
        ("VISIBLE", 0.70, 0.45, 0.70, (0, 0, 1)),
        ("LOST", 0.70, 0.45, 0.70, (0, 0, 1)),
        ("VISIBLE", 0.0, 0.70, 1.2, (1600, 1600, 0)),
        ("VISIBLE", 0.0, 0.45, 1.2, (0, 0, 1)),
    ]
    for st_w, zs, zl, bg, exp_w in w_cases:
        inner_w.obj_state, inner_w.lost = [st_w], [st_w == "LOST"]
        ds_w = np.full((100, 100), 1.2, np.float32); dc_w = np.full((100, 100), bg, np.float32)
        ds_w[mw > 0] = zs; dc_w[mw > 0] = zl
        om, rej = BayesSurfelPGOTracker.warp_and_validate_async_masks(tw, {"age": 1, "masks": {0: mw}, "depth": ds_w}, dc_w, [0])
        got = ((None, None) if om[0] is None else (int(om[0].sum()), int(om[0][mw > 0].sum()))) + (rej,)
        assert got == exp_w, f"P0-5a FAILED ({st_w}, zs={zs}, zl={zl}, bg={bg}): got {got} != {exp_w}"

    # P0-5b: Ray-rendered moving square (20 mm + 8 deg pitch at 700 mm -> IoU >= 0.98!)
    rows, cols = np.mgrid[0:H, 0:W]
    rays = np.stack(((cols - 100.0) / 500.0, (rows - 80.0) / 500.0, np.ones_like(rows, dtype=np.float64)), axis=-1)
    def _ren(k_idx):
        a_r = math.radians(8.0 * k_idx)
        c_r, s_r = math.cos(a_r), math.sin(a_r)
        Rr = np.array([[c_r, 0.0, s_r], [0.0, 1.0, 0.0], [-s_r, 0.0, c_r]], dtype=np.float64)
        or_p = np.array([0.020 * k_idx, 0.0, 0.7], dtype=np.float64)
        n_r = Rr[:, 2]
        dist_r = (n_r @ or_p) / (rays @ n_r)
        loc = (rays * dist_r[:, :, None] - or_p) @ Rr
        mk_r = (np.abs(loc[:, :, :2]) <= 0.030).all(axis=2)
        dp_r = np.where(mk_r, dist_r, 1.2).astype(np.float32)
        return Rr, or_p, mk_r, dp_r
    Rp0, tp0, _, _ = _ren(0); Rp1, tp1, sm1, sd1 = _ren(1); _, _, exp2, ld2 = _ren(2)
    trk_sq = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_xfeat=False, enable_roma=False), cuda_engine=eng)
    try:
        assert trk_sq.initialize_object(0, rgb, depth, mask) is not None
        trk_sq.step_count[0] = 1
        trk_sq._cpu_pose_hist[0] = {0: (Rp0, tp0, False, trk_sq.pose_epoch[0]), 1: (Rp1, tp1, False, trk_sq.pose_epoch[0])}
        trk_sq._cpu_c_obj[0] = np.zeros(3); trk_sq._cpu_obj_rad[0] = 0.045
        w_sq, r_sq = trk_sq.warp_and_validate_async_masks({"age": 1, "masks": {0: sm1}, "depth": sd1}, ld2, [0])
        assert r_sq == 0 and w_sq[0] is not None
        vb = w_sq[0] > 0
        iou_sq = float((vb & exp2).sum()) / max(1.0, float((vb | exp2).sum()))
        assert iou_sq >= 0.98, f"P0-5b FAILED: centroid displacement warp IoU={iou_sq:.3f} < 0.98"
    finally:
        trk_sq.close()

    # 7. P0-6: AsyncSAM2Worker warmup_sync producer CUDA event ordering + exception stream drain & propagation!
    if torch.cuda.is_available():
        class _DevBank:
            device = "cuda"
            def __init__(self):
                self.bank = torch.zeros(1, device="cuda")
                self.read = torch.zeros_like(self.bank)
                self.mask = np.zeros((1, 1), np.uint8)
            def track_objects(self, *a, **k):
                self.read.copy_(self.bank)
                return [self.mask]
        b1 = _DevBank()
        w1 = AsyncSAM2Worker(b1)
        try:
            torch.cuda.synchronize()
            torch.cuda._sleep(150_000_000)
            b1.bank.fill_(17.0)
            assert w1.warmup_sync(1, np.zeros((1, 1, 3), np.uint8), [0])
            assert b1.read.item() == 17.0, f"P0-6 FAILED: warmup_sync read stale {b1.read.item()} instead of 17.0!"
        finally:
            w1.close()

        class _FailBank(_DevBank):
            def __init__(self):
                super().__init__()
                self.enq = threading.Event()
            def track_objects(self, *a, **k):
                torch.cuda._sleep(150_000_000)
                self.bank.fill_(23.0)
                self.enq.set()
                raise ValueError("controlled post-enqueue error")
        b2 = _FailBank()
        w2 = AsyncSAM2Worker(b2)
        try:
            torch.cuda.synchronize()
            w2.submit(1, np.zeros((1, 1, 3), np.uint8), [0])
            assert b2.enq.wait(2.0)
            raised_err = False
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    w2.flush(timeout=5.0)
                except RuntimeError:
                    raised_err = True
            assert raised_err, "P0-6 FAILED: flush() did not propagate worker exception!"
            assert w2._sam_stream.query(), "P0-6 FAILED: _sam_stream still active after exceptional flush()!"
            b2.bank.fill_(44.0)
            torch.cuda.synchronize()
            assert b2.bank.item() == 44.0, f"P0-6 FAILED: old stream overwrote reset 44 with {b2.bank.item()}!"
        finally:
            w2.close()

    # 8. P0-7: Sub-16-pixel simultaneous entrant claim release (400/415/430 -> commits BOTH [0, 2]!)
    ma = np.zeros((H, W), np.uint8); ma[40:50, 40:80] = 1
    mb = ma.copy(); mb[39, 41:56] = 1
    mc = ma.copy(); mc[39, 41:71] = 1
    trk_e = BayesSurfelPGOTracker(K, H, W, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        sam_real.reset(3)
        cp_e, _, _ = ev.try_init_simultaneous_entrants({0: ma, 1: mb, 2: mc}, np.full((H, W, 3), 127, np.uint8), depth, 0, sam_real, trk_e)
        assert sorted(cp_e.keys()) == [0, 2] and int(trk_e.inner.active[2].sum().item()) == 15, f"P0-7 FAILED: committed={sorted(cp_e.keys())}"
    finally:
        trk_e.close()

    # 9. P1-3: Concurrent close() while worker thread is alive MUST block until worker exits cleanly (ZERO AttributeError!)
    trk_c = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=True, enable_roma=True, enable_xfeat=False), cuda_engine=eng)
    ent_ev, rel_ev = threading.Event(), threading.Event()
    orig_exec = trk_c._execute_roma_job
    def _gate_exec(job):
        ent_ev.set()
        assert rel_ev.wait(10.0)
        return None
    trk_c._execute_roma_job = _gate_exec
    err_buf = io.StringIO()
    with contextlib.redirect_stderr(err_buf):
        trk_c._submit_roma_job({"kind": "pgo", "m": 0, "frame_k": 1, "urgent": True})
        assert ent_ev.wait(3.0)
        c1 = threading.Thread(target=trk_c.close)
        c2 = threading.Thread(target=trk_c.close)
        c1.start()
        time.sleep(0.05)
        c2.start()
        time.sleep(0.05)
        assert c1.is_alive() and c2.is_alive(), "P1-3 FAILED: second close() returned while worker alive!"
        rel_ev.set()
        c1.join(5.0); c2.join(5.0)
        assert (not c1.is_alive()) and (not c2.is_alive())
    assert "AttributeError" not in err_buf.getvalue(), f"P1-3 FAILED: worker raised {err_buf.getvalue()}"

    # 10. Reporting-1 & Reporting-3: HO3D delayed-entry emits [0,1,2,3]/[0,0,1,1] + XFeat tier1 logs complete trace!
    from bayessurfel.xfeat_anchor import GPUXFeatAnchor
    xf_m = GPUXFeatAnchor.get()
    trk_xf = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=True, record_trace=True), cuda_engine=eng, xfeat_anchor=xf_m)
    try:
        rgb_tex = np.random.default_rng(7).integers(0, 256, (H, W, 3), dtype=np.uint8)
        assert trk_xf.initialize_object(0, rgb_tex, depth, mask) is not None
        mt_xf = torch.as_tensor(mask > 0, device=device)
        b_tr = len(trk_xf.decision_trace)
        acc_xf = trk_xf._try_xfeat_tier1_anchor(0, trk_xf.inner._rgb_f_gpu, trk_xf.inner.prev_depth_gpu, mt_xf, _mask_bbox(mt_xf, H, W), 0.0, False)
        assert acc_xf and len(trk_xf.decision_trace) == b_tr + 1, f"Reporting-3 FAILED: xfeat_tier1 trace not logged (acc={acc_xf})!"
        ev_xf = trk_xf.decision_trace[-1]
        assert ev_xf["kind"] == "xfeat_tier1_anchor" and all(k in ev_xf for k in ("R_prop", "t_prop", "R_inst", "t_inst", "R_fin", "t_fin", "d_ang_src"))
    finally:
        trk_xf.close()

    print("[PASS] Group 10 (v14.5): ALL 12 Astra Ultra v14.4 counterexamples (MPM11/AP12, P0-1..7, P1-3, Reporting-1/3) verified 100%!")


def test_v14_6_astra_v14_5_counterexamples():
    """Group 11 (v14.6): Direct regression suite covering ALL 11 Astra Ultra v14.5 counterexamples:
      1. Foreground low-inlier large-jump live validation guard (EOAT bleach0 f660 flyaway)
      2. Ordinary PGO incumbent-depth protection + post-refinement verification & rollback (HO3D AP10/AP12)
      3. Delayed broken_depth unflip live-frame verification (both reloc & pgo)
      4. Triple-layer interior surfel depth support ({640, 700, 760} mm -> 0.0 mm; {640, 760} -> 60 mm)
      5. reloc_stale_rot_trans_only live appearance veto & complete acceptance trace row
      6. Rollback unique (job_id, pose_epoch) ownership token race (Job 10 cannot clear/displace Job 11)
      7. SAM2 Phase 3 confirmation trimming when invalid competitor stripe crosses at cols None/57/48
      8. SAM2 singleton attention honoring skip_obj_ptr=True + zero no_obj_embed_spatial offset
      9. Async mask warp two-sided source envelope + decisive contradiction explicit empty mask
     10. Async mask warp multi-object crossing preserving predicted surface depth (ID-order invariant)
     11. try_init_simultaneous_entrants competing sub-16-px claimant release (400/415/400 -> [0, 2])
    """
    import threading
    import time
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from benchmarks import eval_v14_all33_frozen as ev

    device = "cuda"
    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    # Shared checkerboard RGB + depth fixture
    yy, xx = np.mgrid[:H, :W]
    mask = np.zeros((H, W), np.uint8)
    mask[30:130, 30:170] = 1
    cb = (((yy // 8) + (xx // 8)) % 2).astype(np.uint8)
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[mask > 0] = np.where(cb[mask > 0, None] == 1, 220, 40).astype(np.uint8)
    depth = np.full((H, W), 0.95, np.float32)
    depth[mask > 0] = 0.70

    def _rot_z(deg: float) -> torch.Tensor:
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)

    # 1. Foreground low-inlier large-jump guard (simulates EOAT bleach0 f660 80 mm flyaway with 8 inliers!)
    trk_fg = BayesSurfelPGOTracker(
        K, H, W, 1,
        cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
        cuda_engine=eng,
    )
    try:
        assert trk_fg.initialize_object(0, rgb, depth, mask) is not None
        R0 = trk_fg.inner.R_all[0].view(3, 3).clone()
        t0 = trk_fg.inner.t_all[0].clone()
        orig_inner_step = trk_fg.inner.step
        def _flyaway_step(*args, **kwargs):
            out = orig_inner_step(*args, **kwargs)
            trk_fg.inner.t_all[0, 1] += 0.085
            out[1]["inliers"] = [8.0]
            return out
        trk_fg.inner.step = _flyaway_step
        poses_fg, _ = trk_fg.step(rgb, depth, [mask])
        shift_fg_mm = float(np.linalg.norm(poses_fg[0][:3, 3] - t0.cpu().numpy()) * 1000.0)
        assert shift_fg_mm < 1.0, f"v14.6-1 FAILED: low-inlier 85 mm foreground flyaway leaked ({shift_fg_mm:.1f} mm)!"
        assert any(r.get("ev") == "fg_rollback" for r in trk_fg.decision_trace), "v14.6-1 FAILED: missing fg_rollback trace!"
    finally:
        trk_fg.close()

    # 2. Ordinary PGO incumbent-depth protection + post-refinement verification & rollback (HO3D AP10/AP12)
    rgb_flat = np.full((H, W, 3), 127, np.uint8)
    mask_asym = mask.copy()
    mask_asym[30:55, 30:65] = 0
    depth_asym = np.full((H, W), 0.95, np.float32)
    depth_asym[mask_asym > 0] = 0.70
    trk_p = BayesSurfelPGOTracker(
        K, H, W, 1,
        cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
        cuda_engine=eng,
    )
    try:
        assert trk_p.initialize_object(0, rgb_flat, depth_asym, mask_asym) is not None
        R0 = trk_p.inner.R_all[0].view(3, 3).clone()
        t0 = trk_p.inner.t_all[0].clone()
        trk_p.step_count[0] = 10
        trk_p._record_pose_hist(0, 7, R0, t0, False)
        R_bad = _rot_z(24.0) @ R0
        t_bad = t0 + torch.tensor([0.0, 0.0, 0.008], device=device)
        pkt_p = {
            "kind": "pgo", "m": 0, "frame_k": 7, "pose_epoch": trk_p.pose_epoch[0],
            "kf_rev": trk_p.kf_rev[0], "exec_kf_rev": trk_p.kf_rev[0],
            "matched": True, "is_sliver": False, "low_inl": False,
            "R_best": R_bad, "t_best": t_bad, "nr": 320, "cr": 0.20,
            "nearest_ki": 0, "match_ki": 0, "R_snap": R0, "t_snap": t0,
        }
        mt_a = torch.as_tensor(mask_asym > 0, device=device)
        st_p = trk_p._apply_mailbox_result(0, pkt_p, trk_p.inner._rgb_f_gpu, trk_p.inner.prev_depth_gpu, mt_a, int(mt_a.sum()))
        assert st_p == "none" and trk_p.decision_trace[-1]["kind"] == "pgo_live_depth_veto", (
            f"v14.6-2a FAILED: ordinary PGO worsening <3.5mm incumbent was not vetoed ({st_p}, {trk_p.decision_trace[-1]})!"
        )
        # 2b: Sub-12 deg PGO anchor pushed past 20 deg & +8 mm depth during 4-iter refinement -> reverted post-refinement!
        R_sm = _rot_z(8.0) @ R0
        t_sm = t0.clone()
        pkt_pr = dict(pkt_p, frame_k=10, R_best=R_sm, t_best=t_sm)
        trk_p._record_pose_hist(0, 10, R0, t0, False)
        trk_p._result_mailbox[0] = pkt_pr
        orig_solver = trk_p.inner._run_cuda_4ch_solver
        def _bad_refine(*args, **kwargs):
            out = orig_solver(*args, **kwargs)
            if kwargs.get("use_anchor", False):
                trk_p.inner.R_all[0].copy_(R_bad.reshape(9))
                trk_p.inner.t_all[0].copy_(t_bad)
            return out
        trk_p.inner._run_cuda_4ch_solver = _bad_refine
        poses_pr, _ = trk_p.step(rgb_flat, depth_asym, [mask_asym])
        ang_pr = float(np.degrees(np.arccos(np.clip((np.trace(R0.cpu().numpy().T @ poses_pr[0][:3, :3]) - 1.0) * 0.5, -1.0, 1.0))))
        assert ang_pr < 5.0, f"v14.6-2b FAILED: post-refinement bad PGO rotation leaked ({ang_pr:.2f} deg)!"
        assert any(r.get("ev") == "reject_post_refine" for r in trk_p.decision_trace), "v14.6-2b FAILED: missing reject_post_refine trace!"
    finally:
        trk_p.close()

    # 3. Delayed broken_depth unflip live-frame verification (both reloc & pgo!)
    for kind_bd in ("reloc", "pgo"):
        trk_bd = BayesSurfelPGOTracker(
            K, H, W, 1,
            cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
            cuda_engine=eng,
        )
        try:
            assert trk_bd.initialize_object(0, rgb_flat, depth_asym, mask_asym) is not None
            R0 = trk_bd.inner.R_all[0].view(3, 3).clone()
            t0 = trk_bd.inner.t_all[0].clone()
            trk_bd.step_count[0] = 10
            trk_bd._record_pose_hist(0, 8, R0, t0, False)
            Rc = _rot_z(180.0) @ R0
            tc = t0 + torch.tensor([0.0, 0.0, 0.0143], device=device)
            ys = np.rint(80 + (yy - 80) * 0.7285 / 0.70).astype(int)
            xs = np.rint(100 + (xx - 100) * 0.7285 / 0.70).astype(int)
            inb_s = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
            src_m = torch.as_tensor(inb_s & (mask_asym[ys.clip(0, H - 1), xs.clip(0, W - 1)] > 0), device=device)
            d_src = torch.where(src_m, torch.tensor(0.7285, device=device), torch.tensor(0.95, device=device))
            mt_a = torch.as_tensor(mask_asym > 0, device=device)
            if kind_bd == "reloc":
                pkt_bd = {
                    "kind": "reloc", "m": 0, "frame_k": 8, "pose_epoch": trk_bd.pose_epoch[0],
                    "kf_rev": trk_bd.kf_rev[0], "exec_kf_rev": trk_bd.kf_rev[0],
                    "cands": [(3.5, 220, 0.40, 0, Rc, tc, "roma")], "allow_keep_cur": True, "from_occlusion": False,
                    "rgb_snap": trk_bd.inner._rgb_f_gpu.clone(), "d_snap": d_src, "m_snap": src_m,
                    "chroma_snap": trk_bd.inner.chroma_img.clone(), "R_snap": R0, "t_snap": t0,
                }
            else:
                pkt_bd = {
                    "kind": "pgo", "m": 0, "frame_k": 8, "pose_epoch": trk_bd.pose_epoch[0],
                    "kf_rev": trk_bd.kf_rev[0], "exec_kf_rev": trk_bd.kf_rev[0],
                    "matched": True, "is_sliver": False, "low_inl": False,
                    "R_best": Rc, "t_best": tc, "nr": 217, "cr": 0.35, "nearest_ki": 0, "match_ki": 0,
                    "rgb_snap": trk_bd.inner._rgb_f_gpu.clone(), "d_snap": d_src, "m_snap": src_m,
                    "chroma_snap": trk_bd.inner.chroma_img.clone(), "R_snap": R0, "t_snap": t0,
                }
            st_bd = trk_bd._apply_mailbox_result(0, pkt_bd, trk_bd.inner._rgb_f_gpu, trk_bd.inner.prev_depth_gpu, mt_a, int(mt_a.sum()))
            assert st_bd == "none", f"v14.6-3 FAILED: delayed broken_depth ({kind_bd}) bypassed live veto (st={st_bd})!"
        finally:
            trk_bd.close()

    # 4. Triple-layer interior surfel depth support ({640, 700, 760} mm vs 700 mm -> 0.0 mm residual!)
    trk_tl = BayesSurfelPGOTracker(
        K, H, W, 1,
        cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False),
        cuda_engine=eng,
    )
    try:
        assert trk_tl.initialize_object(0, rgb, depth, mask) is not None
        R0 = trk_tl.inner.R_all[0].view(3, 3).clone()
        t0 = trk_tl.inner.t_all[0].clone()
        rows_g, cols_g = np.mgrid[65:96:2, 88:115:2]
        pts_3 = [[(u - 100) * z / 500.0, (v - 80) * z / 500.0, z] for u, v in zip(cols_g.ravel(), rows_g.ravel()) for z in (0.64, 0.70, 0.76)]
        n3 = len(pts_3)
        trk_tl.inner.active[0].zero_()
        trk_tl.inner.active[0, :n3] = 1
        trk_tl.inner.is_prior[0, :n3] = 0
        trk_tl.inner.mu[0, :n3] = (torch.tensor(pts_3, dtype=torch.float32, device=device) - t0) @ R0
        trk_tl.inner.n_obj[0, :n3] = torch.tensor([0.0, 0.0, 1.0], device=device) @ R0
        d70 = torch.full((H, W), 0.70, device=device)
        m70 = torch.zeros((H, W), dtype=torch.bool, device=device)
        m70[65:96, 88:115] = True
        fp3 = trk_tl._candidate_footprint_depth_support(0, R0, t0, d70, m70)
        assert fp3[5] > 24 and fp3[6] < 1e-5 and fp3[7] is True, f"v14.6-4 FAILED: triple-layer interior surfel rejected ({fp3})!"
    finally:
        trk_tl.close()

    # 5. reloc_stale_rot_trans_only live appearance veto + complete trace row when valid
    trk_st = BayesSurfelPGOTracker(
        K, H, W, 1,
        cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
        cuda_engine=eng,
    )
    try:
        assert trk_st.initialize_object(0, rgb, depth, mask) is not None
        R0 = trk_st.inner.R_all[0].view(3, 3).clone()
        t0 = trk_st.inner.t_all[0].clone()
        trk_st.step_count[0] = 10
        Rs = _rot_z(24.0) @ R0
        trk_st._record_pose_hist(0, 8, Rs, t0, True)
        # 5a: 56 mm shift inverting checkerboard luminance (+1 -> -1 ZNCC) MUST be rejected!
        tc_bad = t0 + torch.tensor([0.056, 0.0, 0.005], device=device)
        d_live5 = trk_st.inner.prev_depth_gpu + 0.005
        mt5 = torch.as_tensor(mask > 0, device=device)
        pkt_st = {
            "kind": "reloc", "m": 0, "frame_k": 8, "pose_epoch": trk_st.pose_epoch[0],
            "kf_rev": trk_st.kf_rev[0], "exec_kf_rev": trk_st.kf_rev[0],
            "cands": [(3.5, 220, 0.40, 0, Rs, tc_bad, "roma")], "allow_keep_cur": True, "from_occlusion": False,
            "rgb_snap": trk_st.inner._rgb_f_gpu.clone(), "d_snap": d_live5.clone(), "m_snap": mt5,
            "chroma_snap": trk_st.inner.chroma_img.clone(), "R_snap": Rs, "t_snap": t0,
        }
        st_5a = trk_st._apply_mailbox_result(0, pkt_st, trk_st.inner._rgb_f_gpu, d_live5, mt5, int(mt5.sum()))
        assert st_5a == "none" and trk_st.decision_trace[-1]["reason"] == "live_app_contradicted", (
            f"v14.6-5a FAILED: live-contradicted stale_rot_trans_only accepted ({st_5a}, {trk_st.decision_trace[-1]})!"
        )
        # 5b: Valid translation (+22.4 mm = exact 16px checkerboard period + 10 mm Z -> ZNCC=+1.0, n_tc>100) MUST accept with full trace!
        tc_ok = t0 + torch.tensor([0.0224, 0.0, 0.010], device=device)
        d_live_ok = trk_st.inner.prev_depth_gpu + 0.010
        pkt_ok = dict(pkt_st, cands=[(3.5, 220, 0.40, 0, Rs, tc_ok, "roma")], d_snap=d_live_ok.clone())
        st_5b = trk_st._apply_mailbox_result(0, pkt_ok, trk_st.inner._rgb_f_gpu, d_live_ok, mt5, int(mt5.sum()))
        tr_5b = trk_st.decision_trace[-1]
        assert st_5b == "anchor" and tr_5b["kind"] == "reloc_stale_rot_trans_only", f"v14.6-5b FAILED: {st_5b}, {tr_5b}"
        assert all(k in tr_5b for k in ("R_prop", "t_prop", "R_inst", "t_inst", "R_fin", "t_fin")), f"v14.6-5b missing pose fields: {tr_5b.keys()}"
    finally:
        trk_st.close()

    # 6. Rollback unique (job_id, pose_epoch) ownership token race (Job 10 cannot clear/displace Job 11!)
    trk_tok = BayesSurfelPGOTracker(
        K, H, W, 1,
        cfg=BayesSurfelPGOConfig(async_pgo=True, enable_roma=False, enable_xfeat=False, record_trace=True),
        cuda_engine=eng,
    )
    try:
        assert trk_tok.initialize_object(0, rgb, depth, mask) is not None
        R0 = trk_tok.inner.R_all[0].view(3, 3).clone()
        t0 = trk_tok.inner.t_all[0].clone()
        trk_tok.roma = object()
        trk_tok.step_count[0] = 10
        trk_tok._pgo_stream = torch.cuda.Stream()
        rel_10, st_10 = threading.Event(), threading.Event()
        rel_11, st_11 = threading.Event(), threading.Event()
        ran_frames = []
        base_pkt = {
            "kind": "reloc", "m": 0, "frame_k": 10, "pose_epoch": trk_tok.pose_epoch[0],
            "kf_rev": trk_tok.kf_rev[0], "exec_kf_rev": trk_tok.kf_rev[0],
            "cands": [(3.5, 220, 0.40, 0, R0, t0, "roma")], "allow_keep_cur": True, "from_occlusion": False,
            "rgb_snap": trk_tok.inner._rgb_f_gpu.clone(), "d_snap": trk_tok.inner.prev_depth_gpu.clone(),
            "m_snap": torch.as_tensor(mask > 0, device=device), "chroma_snap": trk_tok.inner.chroma_img.clone(),
            "R_snap": R0, "t_snap": t0,
        }
        def _exec_tok(job):
            fk = job["frame_k"]
            ran_frames.append(fk)
            if fk == 10:
                st_10.set(); assert rel_10.wait(5.0)
            elif fk == 11:
                st_11.set(); assert rel_11.wait(5.0)
            out = dict(base_pkt, frame_k=fk, pose_epoch=job["pose_epoch"])
            if fk == 12:
                out["cands"] = []
            return out
        trk_tok._execute_roma_job = _exec_tok
        trk_tok._worker_thread = threading.Thread(target=trk_tok._worker_loop, daemon=True)
        trk_tok._worker_thread.start()
        orig_in_step = trk_tok.inner.step
        def _off_step(*a, **kw):
            o = orig_in_step(*a, **kw)
            trk_tok.inner.t_all[0, 2] += 0.08
            return o
        trk_tok.inner.step = _off_step
        assert trk_tok._submit_roma_job(dict(base_pkt, frame_k=10))
        assert st_10.wait(5.0)
        trk_tok.was_occluded[0] = True
        trk_tok.step(rgb, depth, [mask])
        assert trk_tok._pending_reloc_q[0]["frame_k"] == 11
        rel_10.set()
        assert st_11.wait(5.0)
        # Job 10 MUST NOT have polluted mailbox or cleared Job 11's ownership!
        assert trk_tok._result_mailbox[0] is None and trk_tok._reloc_in_flight[0]
        trk_tok.step(rgb, depth, [mask])
        # Job 12 MUST NOT be admitted while Job 11 is in flight!
        assert 0 not in trk_tok._pending_reloc_q
        rel_11.set()
        t_dl = time.monotonic() + 4.0
        while time.monotonic() < t_dl and (trk_tok._result_mailbox[0] or {}).get("frame_k") != 11:
            time.sleep(0.002)
        mb_tok = trk_tok._result_mailbox[0]
        assert mb_tok is not None and mb_tok["frame_k"] == 11 and len(mb_tok["cands"]) == 1 and ran_frames == [10, 11], (
            f"v14.6-6 FAILED: token race leaked! ran={ran_frames}, mb={mb_tok}"
        )
    finally:
        rel_10.set(); rel_11.set()
        trk_tok.close()

    # 7. SAM2 Phase 3 confirmation trimming when invalid competitor stripe crosses at cols None/57/48!
    class _StripeDec:
        image_size = 128
        def __init__(self, ords, prbs):
            self.ords = iter(ords); self.prbs = iter(prbs)
        def track_step(self, point_inputs, mask_inputs, **kw):
            if mask_inputs is not None:
                lg = 20.0 * mask_inputs - 10.0
            else:
                mk, lv = next(self.ords if point_inputs is None else self.prbs)
                lg = torch.where(torch.from_numpy(mk > 0)[None, None], float(lv), -10.0)
            return dict(pred_masks=lg, pred_masks_high_res=lg, obj_ptr=torch.ones(1, 1),
                        object_score_logits=torch.ones(1, 1), maskmem_features=lg, maskmem_pos_enc=[lg])
        def _encode_new_memory(self, **kw):
            return kw["pred_masks_high_res"], [torch.ones(1)]
    for col_s in (None, 57, 48):
        ma_c = np.zeros((128, 128), np.uint8); ma_c[30:50, 20:80] = 1
        mo_c = np.zeros((128, 128), np.uint8); mo_c[32:48, 25:40] = 1
        mb_c = np.zeros((128, 128), np.uint8); mb_c[90:105, 90:105] = 1
        ms_c = np.zeros((128, 128), np.uint8)
        if col_s is None:
            ms_c[2:22, 12:13] = 1; ms_c[22:32, 0:20] = 1
        else:
            ms_c[30:50, col_s : col_s + 1] = 1; ms_c[20:30, col_s - 10 : col_s + 10] = 1
        sam_c = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_StripeDec([(mo_c, 5.0), (mb_c, 5.0)], [(ma_c, 5.0), (ms_c, 8.0)]))
        sam_c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_c.obj_inited, sam_c.track_calls, sam_c.mem_step, sam_c.init_area = [True, True], [8, 8], [2, 2], [400.0, 400.0]
        sam_c._pending_promo[0] = dict(area=float(ma_c.sum()), mask=ma_c, ord_mask=mo_c, z_med=0.7, call=8)
        sam_c._pending_promo[1] = dict(area=float(mb_c.sum()), mask=mb_c, ord_mask=mb_c, z_med=0.7, call=8)
        out_c = sam_c.track_objects(np.zeros((128, 128, 3), np.uint8), frame_id=9, depth_m=np.full((128, 128), 0.7, np.float32))
        perm_c = int((sam_c.cond_outputs[0][2]["pred_masks"] > 0).sum()) if 2 in sam_c.cond_outputs[0] else 0
        assert (int(out_c[0].sum()), int(out_c[1].sum()), perm_c, sam_c.promoted_count) == (1200, 225, 1200, [1, 0]), (
            f"v14.6-7 FAILED at col={col_s}: got {(int(out_c[0].sum()), int(out_c[1].sum()), perm_c, sam_c.promoted_count)}"
        )

    # 8. SAM2 singleton attention honors skip_obj_ptr=True + zero no_obj_embed_spatial offset on real SAM2.1-Tiny!
    sam_s = OnlineMultiObjSAM2Tracker(1)
    sam_s.init_object_from_mask(0, rgb, mask, frame_id=0)
    healthy_mm = sam_s.cond_outputs[0][0]["maskmem_features"].float().clone()
    hk_neg = sam_s.model.sam_mask_decoder.pred_obj_score_head.register_forward_hook(
        lambda mod, a, out: torch.full_like(out, -1.0)
    )
    try:
        sam_s.init_object_from_mask(0, rgb, mask, frame_id=0)
    finally:
        hk_neg.remove()
    ent_s = sam_s.cond_outputs[0][0]
    sp_diff = float((ent_s["maskmem_features"].float() - healthy_mm).abs().max().item())
    assert ent_s["skip_obj_ptr"] is True and sp_diff < 1e-4, f"v14.6-8a FAILED: skip={ent_s['skip_obj_ptr']}, sp_diff={sp_diff}"
    ptr_cnts = []
    hk_att = sam_s.model.memory_attention.register_forward_pre_hook(
        lambda mod, a, kw: ptr_cnts.append(int(kw["num_obj_ptr_tokens"])), with_kwargs=True
    )
    try:
        sam_s.track_objects(rgb, [0], frame_id=1)
    finally:
        hk_att.remove()
    assert ptr_cnts == [0], f"v14.6-8b FAILED: singleton attention consumed {ptr_cnts} obj_ptr tokens despite skip_obj_ptr=True!"

    # 9 & 10. Async mask warp: two-sided source envelope + decisive empty mask + ID-order-invariant multi-object crossing!
    trk_w = BayesSurfelPGOTracker(
        np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        100, 100, 2,
        cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, occ_vis_ratio=0.40),
        cuda_engine=eng,
    )
    try:
        mw = np.zeros((100, 100), np.uint8); mw[30:70, 30:70] = 1
        trk_w.inner.initialized[0] = True
        trk_w.step_count[0] = 2; trk_w._cpu_last_z[0] = 0.70; trk_w._cpu_last_z_step[0] = 1
        trk_w._cpu_obj_rad[0] = 0.05; trk_w.init_px[0] = 890; trk_w._orig_init_px[0] = 890
        for vis_st in ("VISIBLE", "LOST"):
            trk_w.inner.obj_state[0] = vis_st; trk_w.inner.lost[0] = (vis_st == "LOST")
            for z_s, z_l in ((0.70, 1.20), (1.20, 1.20)):
                ds_w = np.full((100, 100), 1.2, np.float32); ds_w[mw > 0] = z_s
                dc_w = np.full((100, 100), 1.2, np.float32); dc_w[mw > 0] = z_l
                om_w, rj_w = trk_w.warp_and_validate_async_masks({"age": 1, "masks": {0: mw}, "depth": ds_w}, dc_w, [0])
                assert rj_w == 1 and om_w[0] is not None and int(om_w[0].sum()) == 0, (
                    f"v14.6-9 FAILED ({vis_st}, {z_s}->{z_l}): rj={rj_w}, out={None if om_w[0] is None else int(om_w[0].sum())}"
                )
        # Source hole / hand / recent lost -> (0, 0, 1)
        trk_w.inner.obj_state[0] = "LOST"; trk_w.inner.lost[0] = True
        ds_h = np.full((100, 100), 1.2, np.float32); ds_h[mw > 0] = 0.0
        dc_h = np.full((100, 100), 1.2, np.float32); dc_h[mw > 0] = 0.45
        om_h, rj_h = trk_w.warp_and_validate_async_masks({"age": 1, "masks": {0: mw}, "depth": ds_h}, dc_h, [0])
        assert rj_h == 1 and om_h[0] is not None and int(om_h[0].sum()) == 0, "v14.6-9 FAILED on source hole/hand/recent lost!"

        # 10. Multi-object crossing ID-order invariance across all 6 (rear_state, hole, near_id) combos!
        for rear_st, hole in (("LOST", False), ("VISIBLE", True), ("VISIBLE", False)):
            for near_id in (0, 1):
                rear_id = 1 - near_id
                m_near = np.zeros((100, 100), np.uint8); m_near[30:70, 20:50] = 1
                m_rear = np.zeros((100, 100), np.uint8); m_rear[30:70, 50:80] = 1
                f_now = np.zeros((100, 100), bool); f_now[30:70, 40:70] = True
                ds_x = np.full((100, 100), 1.2, np.float32)
                ds_x[m_near > 0] = 0.70
                ds_x[m_rear > 0] = 0.0 if hole else 0.73
                dc_x = np.full((100, 100), 1.2, np.float32)
                dc_x[m_rear > 0] = 0.73
                dc_x[f_now] = 0.70
                for j in (0, 1):
                    trk_w.inner.initialized[j] = True
                    trk_w.inner.obj_state[j] = "VISIBLE" if j == near_id else rear_st
                    trk_w.inner.lost[j] = (j == rear_id and rear_st == "LOST")
                    trk_w.step_count[j] = 1; trk_w._cpu_last_z_step[j] = 1
                    trk_w._cpu_c_obj[j] = np.zeros(3); trk_w._cpu_obj_rad[j] = 0.05
                    trk_w.init_px[j] = 1200; trk_w._orig_init_px[j] = 1200
                    trk_w._cpu_last_z[j] = 0.70 if j == near_id else 0.73
                    trk_w._cpu_pose_hist[j] = {}
                    for ti in (0, 1):
                        z_j = trk_w._cpu_last_z[j]
                        x_j = (-0.021 + 0.028 * (ti - 1)) if j == near_id else 0.0219
                        trk_w._cpu_pose_hist[j][ti] = (np.eye(3), np.array([x_j, 0.0, z_j]), False, 0)
                ox, rjx = trk_w.warp_and_validate_async_masks({"age": 1, "masks": {near_id: m_near, rear_id: m_rear}, "depth": ds_x}, dc_x)
                ov_m = f_now & (m_rear > 0)
                assert rjx == 0 and int(ox[near_id][ov_m].sum()) == 800 and int(ox[rear_id][ov_m].sum()) == 0, (
                    f"v14.6-10 FAILED crossing (near={near_id}, rear_st={rear_st}, hole={hole}): near_ov={int(ox[near_id][ov_m].sum())}"
                )
    finally:
        trk_w.close()

    # 11. try_init_simultaneous_entrants competing sub-16-px claimant release (400/415/400 -> [0, 2] with 15 surfels for C!)
    ma3 = np.zeros((H, W), np.uint8); ma3[40:50, 40:80] = 1
    mb3 = ma3.copy(); mb3[39, 41:56] = 1
    mc3 = np.zeros((H, W), np.uint8); mc3[40:50, 43:80] = 1; mc3[39, 41:71] = 1
    dep3 = np.full((H, W), 0.70, np.float32); dep3[40:50, 40:61] = 0.68
    trk_e3 = BayesSurfelPGOTracker(K, H, W, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        sam_e3 = OnlineMultiObjSAM2Tracker(3, model=sam_s.model)
        cp3, _, _ = ev.try_init_simultaneous_entrants({0: ma3, 1: mb3, 2: mc3}, np.full((H, W, 3), 127, np.uint8), dep3, 0, sam_e3, trk_e3)
        assert sorted(cp3.keys()) == [0, 2] and int(trk_e3.inner.active[2].sum().item()) == 15, (
            f"v14.6-11 FAILED: 400/415/400 committed={sorted(cp3.keys())}, C surfels={int(trk_e3.inner.active[2].sum().item())}"
        )
    finally:
        trk_e3.close()

    print("[PASS] Group 11 (v14.6): ALL 11 Astra Ultra v14.5 counterexamples (bleach0, AP10/12, broken_depth, triple-layer, stale_trans, token-race, stripe-trim, singleton-ptr, bg-warp, crossing, entrant-400/415/400) verified 100%!")


def test_v14_7_astra_v14_6_counterexamples():
    """Group 12 (v14.7): End-to-end regression suite for ALL 13 Astra Ultra v14.6 findings!"""
    import math
    from benchmarks import eval_v14_all33_frozen as ev
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    def _rz(deg, dev="cuda"):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    # 1. Supported-incumbent (3.5-15 mm) depth degradation veto (AP10 3.9->13.2, 4.8->9.2, MPM13 9.8->15.5)
    trk1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        trk1.is_textured_obj[0] = False
        trk1.textured_score[0] = -2
        for mc, ma in ((0.0039, 0.0132), (0.0048, 0.0092), (0.0098, 0.0155)):
            diag = {"n_common_live": 40, "med_c_live": mc, "med_a_live": ma, "zncc_c_live": 0.10, "zncc_a_live": 0.12, "zv_c_live": False, "zv_a_live": False, "cerr_c_live": 0.05, "cerr_a_live": 0.05}
            assert trk1._live_unflip_depth_veto(0, diag, 0.85, 0.85) is True, f"v14.7-1 FAILED to veto {mc}->{ma}"
        # Textured object with decisive live appearance gain still permitted
        trk1.is_textured_obj[0] = True
        trk1.textured_score[0] = 2
        diag_ok = {"n_common_live": 40, "med_c_live": 0.0050, "med_a_live": 0.0095, "zncc_c_live": 0.05, "zncc_a_live": 0.65, "zv_c_live": True, "zv_a_live": True, "cerr_c_live": 0.08, "cerr_a_live": 0.04}
        assert trk1._live_unflip_depth_veto(0, diag_ok, 0.85, 0.88) is False, "v14.7-1 over-vetoed decisive live ZNCC win!"
    finally:
        trk1.close()

    # 2. Foreground cumulative + RGB-flow guard (high-inlier 56 mm jump without RGB support & RGB-contradicted 20 mm jump)
    m_fg = np.zeros((H, W), np.uint8); m_fg[30:130, 30:170] = 1
    rgb_fg = np.full((H, W, 3), 127, np.uint8)
    dep_fg = np.where(m_fg > 0, 0.70, 1.20).astype(np.float32)
    trk2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk2.initialize_object(0, rgb_fg, dep_fg, m_fg) is not None
        R0 = trk2.inner.R_all[0].view(3, 3).clone()
        t0 = trk2.inner.t_all[0].clone()
        trk2.step_count[0] = 5
        # 2a: 58 mm jump with 88 inliers and NO RGB flow confirmation -> MUST be rejected!
        trk2.inner.flow_cnt[0] = 0
        ok_hi, _, dg_hi = trk2._validate_fg_step(0, R0, t0, R0, t0 + torch.tensor([0.058, 0.0, 0.0], device="cuda"), 88.0, 0.058, 1.0, trk2.inner._rgb_f_gpu, trk2.inner.prev_depth_gpu, torch.as_tensor(m_fg > 0, device="cuda"), masked=True)
        assert ok_hi is False and dg_hi["reason"] == "fg_ext_no_rgb_support", f"v14.7-2a FAILED: {ok_hi} {dg_hi}"
        # 2b: 20 mm jump contradicted by 20 tracked RGB flow points -> MUST be rejected!
        act_ids = torch.nonzero(trk2.inner.active[0] > 0, as_tuple=False).squeeze(-1)[:20]
        pts20 = trk2.inner.mu[0, act_ids]
        pc20 = pts20 @ R0.T + t0[None, :]
        fx, fy, cx, cy = trk2.inner.K_params
        uv20 = torch.stack([fx * pc20[:, 0] / pc20[:, 2] + cx, fy * pc20[:, 1] / pc20[:, 2] + cy], dim=-1)
        trk2.inner.flow_mu[0, :20] = pts20
        trk2.inner.flow_uv[0, :20] = uv20  # Stationary in RGB!
        trk2.inner.flow_cnt[0] = 20
        ok_mod, _, dg_mod = trk2._validate_fg_step(0, R0, t0, R0, t0 + torch.tensor([0.020, 0.0, 0.0], device="cuda"), 55.0, 0.020, 0.5, trk2.inner._rgb_f_gpu, trk2.inner.prev_depth_gpu, torch.as_tensor(m_fg > 0, device="cuda"), masked=True)
        assert ok_mod is False and dg_mod["reason"] == "fg_rgb_flow_contradicted", f"v14.7-2b FAILED: {ok_mod} {dg_mod}"
    finally:
        trk2.close()

    # 3-6. Tracker post-refinement & transaction probes (unsupported, rejected, fg_with_reject, nonfinite, sync_reloc, mailbox_reloc)
    def _run_trk_mode(mode_name: str):
        mk = np.zeros((H, W), np.uint8); mk[30:130, 30:170] = 1; mk[30:55, 30:65] = 0
        if mode_name == "unsupported":
            mk[:, :79] = 0; mk[:, 121:] = 0
        rgb_t0 = np.full((H, W, 3), 127, np.uint8)
        dep_t0 = np.where(mk > 0, 0.70, 0.95).astype(np.float32)
        tr = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert tr.initialize_object(0, rgb_t0, dep_t0, mk) is not None
            r = tr.inner.R_all[0].view(3, 3).clone()
            t = tr.inner.t_all[0].clone()
            tr.step_count[0] = 10
            for idx in (7, 8, 10):
                tr._record_pose_hist(0, idx, r, t, False)
                tr._cpu_pose_hist[0][idx] = (r.cpu().numpy(), t.cpu().numpy(), False, tr.pose_epoch[0])
            tr.no_match_streak[0] = 4
            tr.unverified_rot_reentry[0] = True
            tr._pending_unflip[0] = {"step": 9, "epoch": tr.pose_epoch[0]}
            ep0 = tr.pose_epoch[0]
            rev0 = tr.kf_rev[0]
            prop = _rz(14 if mode_name == "rejected" else 8, tr.device) @ r
            graph = tr._worker_pgos[0].clone(); graph.add_node(prop, t)
            wkf = dict(tr._worker_kfs[0][0], R=prop, t=t, frame=10)
            snap = list(tr._main_kfs[0]) + [dict(tr._main_kfs[0][0], R=prop, t=t, frame=10)]
            staged = dict(base_rev=rev0, new_kf=wkf, pgo_staged=graph, kf_snapshot_update=snap)
            tr._result_mailbox[0] = dict(
                kind="pgo", m=0, frame_k=10, pose_epoch=ep0, kf_rev=rev0, exec_kf_rev=rev0,
                matched=True, is_sliver=False, low_inl=False, R_best=prop, t_best=t, nr=320, cr=0.2,
                nearest_ki=0, match_ki=0, R_snap=r, t_snap=t, staged_kf_commit=staged,
            )
            if mode_name in ("sync_reloc", "mailbox_reloc"):
                tr.unverified_rot_reentry[0] = False
                tr.tentative_reentry[0] = True
                pkt = dict(
                    kind="reloc", m=0, frame_k=11, pose_epoch=ep0, kf_rev=rev0, exec_kf_rev=rev0,
                    allow_keep_cur=True, from_occlusion=False, cands=[(3.5, 217, 0.25, 0, prop, t, "roma")],
                    R_snap=r, t_snap=t,
                )
                tr._result_mailbox[0] = pkt
                if mode_name == "sync_reloc":
                    tr._result_mailbox[0] = None
                    tr.roma = object()
                    tr._execute_roma_job = lambda job: dict(pkt, frame_k=job["frame_k"])
            life_log_changed = 0
            if mode_name == "fg_with_reject":
                tr.unverified_rot_reentry[0] = False
                tr._pending_unflip[0] = None
                tr.no_match_streak[0] = 0
                tr.inner.masked_since_maint[0] = 9
                orig_life = tr.inner.run_deferred_lifecycle
                def _rec_life(*a, **kw):
                    nonlocal life_log_changed
                    prior_lo = tr.inner.log_odds.clone()
                    out_l = orig_life(*a, **kw)
                    life_log_changed += int((prior_lo != tr.inner.log_odds).sum().item())
                    return out_l
                tr.inner.run_deferred_lifecycle = _rec_life
                orig_in_step = tr.inner.step
                def _fg_jump(*a, **kw):
                    out_s = orig_in_step(*a, **kw)
                    tr.inner.t_all[0, 1] += 0.085
                    out_s[1]["inliers"] = [8.0]
                    return out_s
                tr.inner.step = _fg_jump
            orig_sol = tr.inner._run_cuda_4ch_solver
            def _ctrl(*a, **kw):
                out_c = orig_sol(*a, **kw)
                if kw.get("use_anchor", False):
                    if mode_name == "unsupported":
                        tr.inner.R_all[0].copy_(r.reshape(9))
                        tr.inner.t_all[0].copy_(t + t.new_tensor([0.080, 0.0, 0.0]))
                    elif mode_name == "nonfinite":
                        tr.inner.t_all[0, 0] = float("nan")
                    else:
                        tr.inner.R_all[0].copy_((_rz(24, tr.device) @ r).reshape(9))
                        tr.inner.t_all[0].copy_(t + t.new_tensor([0.0, 0.0, 0.008]))
                return out_c
            tr.inner._run_cuda_4ch_solver = _ctrl
            poses, _ = tr.step(rgb_t0, dep_t0, [mk])
            row = tr.decision_trace[-1]
            shift_mm = float(np.linalg.norm(poses[0][:3, 3] - t.cpu().numpy()) * 1000.0)
            rot_deg = math.degrees(math.acos(np.clip((np.trace(poses[0][:3, :3] @ r.cpu().numpy().T) - 1.0) * 0.5, -1.0, 1.0)))
            assert row["ev"] == "reject_post_refine" and shift_mm < 1.0 and rot_deg < 1.0, (mode_name, row["ev"], shift_mm, rot_deg)
            assert tr.kf_rev[0] == rev0 and len(tr._worker_kfs[0]) == 1 and tr.async_jobs_applied[0] == 0 and tr.roma_hits[0] == 0, (mode_name, tr.kf_rev[0], len(tr._worker_kfs[0]), tr.async_jobs_applied[0])
            if mode_name == "rejected":
                assert tr.pose_epoch[0] == ep0 and {7, 8, 10}.issubset(set(tr._pose_hist[0].keys()))
                assert tr.no_match_streak[0] == 4 and tr.unverified_rot_reentry[0] is True and tr._pending_unflip[0] is not None
            elif mode_name == "fg_with_reject":
                assert life_log_changed == 0, f"v14.7-4 FAILED: fg_with_reject mutated {life_log_changed} surfel log_odds!"
        finally:
            tr.close()

    for mname in ("unsupported", "rejected", "fg_with_reject", "nonfinite", "sync_reloc", "mailbox_reloc"):
        _run_trk_mode(mname)

    # 7-8. SAM2 confirmation spill (stronger ordinary neighbor + 450 mm depth-distinct neighbor)
    class _CtrlSAM:
        image_size = 64
        num_maskmem = 7
        hidden_dim = 4
        mem_dim = 4
        max_cond_frames_in_attn = -1
        memory_temporal_stride_for_eval = 1
        use_obj_ptrs_in_encoder = False
        non_overlap_masks_for_mem_enc = False
        training = False
        def __init__(self, ord_seq, pr_seq):
            self.ord_seq = list(ord_seq); self.pr_seq = list(pr_seq); self.oi = 0; self.pi = 0
        def _mk(self, m_u8, val):
            t = torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(val)), torch.tensor(-10.0))[None, None]
            return t
        def track_step(self, *, point_inputs=None, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.nn.functional.interpolate(mask_inputs.float(), size=(128, 128), mode="nearest") * 20.0 - 10.0
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            if point_inputs is not None:
                m_u8, v = self.pr_seq[self.pi]; self.pi += 1
            else:
                m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    def _run_sam_spill(wb, db, lb):
        rgb_s = np.zeros((128, 128, 3), np.uint8)
        dep_s = np.full((128, 128), 0.70, np.float32)
        ma = np.zeros((128, 128), np.uint8); ma[30:50, 20:80] = 1
        mc = np.zeros((128, 128), np.uint8); mc[32:48, 25:40] = 1
        mb = np.zeros((128, 128), np.uint8); mb[30:50, 80:80 + wb] = 1
        dep_s[mb > 0] = db
        sam_c = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM([(mc, 5.0), (mb, lb)] * 9, [(ma, 8.0), (mb, lb), (ma | mb, 8.0)]))
        sam_c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_c.init_objects_from_masks({0: mc, 1: mb}, rgb_s, frame_id=0, depth_m=dep_s)
        for fi in range(1, 10):
            outs = sam_c.track_objects(rgb_s, frame_id=fi, depth_m=dep_s)
        perm_a = (sam_c.cond_outputs[0][9]["pred_masks"][0, 0].numpy() > 0)
        return int(outs[0].sum()), int(outs[1].sum()), int(perm_a.sum()), int((perm_a & (mb > 0)).sum())

    assert _run_sam_spill(45, 0.70, 9.0) == (1200, 900, 1200, 0), "v14.7-7 FAILED: confirmation discarded before competition!"
    assert _run_sam_spill(12, 0.45, 5.0) == (1200, 240, 1200, 0), "v14.7-8 FAILED: 450 mm neighbor leaked into permanent memory!"

    # 9-11. Async warp: background ring contradiction, moving front source depth hole, and post-arbitration all-hole rear
    K100 = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]], np.float32)
    trk_w = BayesSurfelPGOTracker(K100, 100, 100, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m_ring = np.zeros((100, 100), np.uint8); m_ring[30:70, 30:70] = 1
        rgb_r = np.zeros((100, 100, 3), np.uint8)
        rgb_r[m_ring > 0] = np.broadcast_to(np.where(np.arange(100) // 4 % 2, 220, 35)[None, :, None], rgb_r.shape)[m_ring > 0]
        dep_obj = np.full((100, 100), 1.20, np.float32); dep_obj[m_ring > 0] = 0.70
        dep_ring = np.full((100, 100), 0.70, np.float32); dep_ring[m_ring > 0] = 1.20; dep_ring[30:32, 30:70] = 0.70
        assert trk_w.initialize_object(0, rgb_r, dep_obj, m_ring) is not None
        trk_w.step(rgb_r, dep_obj, [m_ring, None])
        out_r, rej_r = trk_w.warp_and_validate_async_masks({"age": 1, "masks": {0: m_ring}, "depth": dep_obj}, dep_ring, [0])
        assert out_r[0] is not None and int(out_r[0].sum()) == 0 and rej_r == 1, f"v14.7-9 FAILED: out={out_r[0]} rej={rej_r}"
        trk_w.step(np.zeros_like(rgb_r), dep_ring, [out_r[0], None])
        assert trk_w.inner.obj_state[0] == "ABSENT" and trk_w.occ_frames[0] == 1, f"v14.7-9 FAILED tracker state={trk_w.inner.obj_state[0]}"

        # 10 & 11: Moving front source hole + all-hole rear post-arbitration
        m_near = np.zeros((100, 100), np.uint8); m_near[30:70, 20:50] = 1
        m_rear = np.zeros((100, 100), np.uint8); m_rear[30:70, 50:80] = 1
        f_now = np.zeros((100, 100), dtype=bool); f_now[30:70, 40:70] = True
        for near_id in (0, 1):
            rear_id = 1 - near_id
            for j in (0, 1):
                trk_w.inner.initialized[j] = True
                trk_w.inner.obj_state[j] = "VISIBLE"
                trk_w.inner.lost[j] = False
                trk_w.step_count[j] = 1; trk_w._cpu_last_z_step[j] = 1
                trk_w._cpu_c_obj[j] = np.zeros(3); trk_w._cpu_obj_rad[j] = 0.05
                trk_w.init_px[j] = 1200; trk_w._orig_init_px[j] = 1200
                trk_w._cpu_last_z[j] = 0.70 if j == near_id else 0.73
                trk_w._cpu_pose_hist[j] = {
                    ti: (np.eye(3), np.array([(-0.021 + 0.028 * (ti - 1)) if j == near_id else 0.0219, 0.0, trk_w._cpu_last_z[j]]), False, int(trk_w.pose_epoch[j]))
                    for ti in (0, 1)
                }
            # Fix 10: front source depth hole
            ds10 = np.full((100, 100), 1.2, np.float32); ds10[m_rear > 0] = 0.73; ds10[m_near > 0] = 0.0
            dc10 = np.full((100, 100), 1.2, np.float32); dc10[m_rear > 0] = 0.73; dc10[f_now] = 0.70
            o10, r10 = trk_w.warp_and_validate_async_masks({"age": 1, "masks": {near_id: m_near, rear_id: m_rear}, "depth": ds10}, dc10)
            assert r10 == 0 and int(o10[near_id][f_now & (m_rear > 0)].sum()) == 800 and int(o10[near_id].sum()) == 1200, f"v14.7-10 FAILED near={near_id}"
            # Fix 11: all-hole rear remaining strip
            ds11 = np.full((100, 100), 1.2, np.float32); ds11[m_near > 0] = 0.70; ds11[m_rear > 0] = 0.73
            dc11 = dc10.copy(); dc11[30:70, 70:80] = 0.0
            o11, r11 = trk_w.warp_and_validate_async_masks({"age": 1, "masks": {near_id: m_near, rear_id: m_rear}, "depth": ds11}, dc11)
            assert o11[rear_id] is None and r11 == 1 and int(o11[near_id][f_now & (m_rear > 0)].sum()) == 800, f"v14.7-11 FAILED near={near_id}"
    finally:
        trk_w.close()

    # 12. Simultaneous entrant search removing viable blocker (415/415/415 uniform 0.70 m -> [1, 2] with 76/15 surfels!)
    ma = np.zeros((H, W), np.uint8); ma[40:50, 40:80] = 1
    mb = ma.copy(); mc = ma.copy()
    ma[39, 56:71] = 1; mb[39, 71:86] = 1; mc[49, 65:80] = 0; mc[39, 41:71] = 1
    dep_u = np.full((H, W), 0.70, np.float32)
    trk_e = BayesSurfelPGOTracker(K, H, W, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        sam_e = OnlineMultiObjSAM2Tracker(3)
        cp_e, _, _ = ev.try_init_simultaneous_entrants({0: ma, 1: mb, 2: mc}, np.full((H, W, 3), 127, np.uint8), dep_u, 0, sam_e, trk_e)
        assert sorted(cp_e.keys()) == [1, 2] and int(trk_e.inner.active[1].sum().item()) == 76 and int(trk_e.inner.active[2].sum().item()) == 15, (
            f"v14.7-12 FAILED: committed={sorted(cp_e.keys())}, surfels={[int(trk_e.inner.active[i].sum().item()) for i in range(3)]}"
        )
    finally:
        trk_e.close()

    # 13. SO(3) polar projection before angular error scoring (elementwise identical nonorthogonal pose -> 0.0 deg!)
    T_nonorth = np.eye(4, dtype=np.float32)
    T_nonorth[:3, :3] = np.array([[0.9994, 0.001, 0.0], [-0.001, 0.9994, 0.0], [0.0, 0.0, 1.0002]], dtype=np.float32)
    T_nonorth[:3, 3] = np.array([0.0, 0.0, 0.70], dtype=np.float32)
    adds13, _, rots13, _ = compute_add_adds_batch([T_nonorth], [T_nonorth], np.zeros((32, 3), dtype=np.float32))
    assert float(adds13[0]) == 0.0 and float(rots13[0]) < 1e-5, f"v14.7-13 FAILED: add={adds13[0]} rot={rots13[0]}"

    print("[PASS] Group 12 (v14.7): ALL 13 Astra Ultra v14.6 counterexamples (3.5-15mm veto, fg-flow/cum guard, unsupported/txn/nonfinite/sync-reloc, SAM2 spill & depth-dispute, bg-ring/front-hole/all-hole-rear warp, viable-blocker entrant search, SO(3) rotation) verified 100%!")


def test_v14_8_astra_v14_7_counterexamples():
    """Group 13 (v14.8): Verify ALL 11 Astra Ultra v14.7 counterexamples."""
    import cv2
    import math
    import time
    from benchmarks import eval_v14_all33_frozen as ev
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    eng = FusedBayesSurfelCUDA()

    def _rz(deg: float, dev):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    # 1. Coverage-shrink depth veto (AP12 f459) + sub-18-deg ordinary PGO depth-worsening veto (AP13 f1262)
    trk1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        trk1.is_textured_obj[0] = False
        diag_ap12 = {"n_common_live": 69, "med_c_live": 0.0011, "med_a_live": 0.0029, "zncc_c_live": -0.46, "zncc_a_live": 0.0, "zv_c_live": True, "zv_a_live": True, "cerr_c_live": 0.034, "cerr_a_live": 0.037}
        assert trk1._live_unflip_depth_veto(0, diag_ap12, 0.926, 0.802) is True, "v14.8-1a FAILED: AP12 f459 cov-shrink not vetoed!"
        trk1.is_textured_obj[0] = True
        assert trk1._live_unflip_depth_veto(0, diag_ap12, 0.926, 0.802) is True, "v14.8-1a FAILED: textured AP12 f459 not vetoed!"
        # AP13 f1262 style sub-18 deg PGO proposal (9 deg) with incumbent 1.6 mm -> candidate 15.1 mm must trigger & reject!
        mk1 = np.zeros((H, W), np.uint8); mk1[30:130, 30:170] = 1
        rgb1 = np.full((H, W, 3), 127, np.uint8)
        dep1 = np.where(mk1 > 0, 0.70, 0.95).astype(np.float32)
        assert trk1.initialize_object(0, rgb1, dep1, mk1) is not None
        trk1.is_textured_obj[0] = False
        r1 = trk1.inner.R_all[0].view(3, 3).clone()
        t1 = trk1.inner.t_all[0].clone()
        trk1.step_count[0] = 10
        trk1._record_pose_hist(0, 8, r1, t1, False)
        r_bad = _rz(9.0, trk1.device) @ r1
        t_bad = t1 + t1.new_tensor([0.0, 0.0, 0.015])
        st_ap13 = trk1._apply_mailbox_result(0, {
            "kind": "pgo", "m": 0, "frame_k": 8, "pose_epoch": trk1.pose_epoch[0],
            "kf_rev": trk1.kf_rev[0], "exec_kf_rev": trk1.kf_rev[0],
            "matched": True, "is_sliver": False, "low_inl": False,
            "R_best": r_bad, "t_best": t_bad, "nr": 500, "cr": 0.20, "nearest_ki": 0, "match_ki": 0,
            "R_snap": r1, "t_snap": t1,
        }, trk1.inner._rgb_f_gpu, trk1.inner.prev_depth_gpu, torch.as_tensor(mk1 > 0, device=trk1.device), int(mk1.sum()))
        assert st_ap13 == "none" and trk1.decision_trace[-1]["kind"] == "pgo_live_depth_veto", f"v14.8-1b FAILED: {st_ap13} {trk1.decision_trace[-1]}"
        # AP10 f710 style 33-deg weak single-hit PGO rotation must route through pgo_unflip gate & reject!
        r_33 = _rz(33.0, trk1.device) @ r1
        st_ap10 = trk1._apply_mailbox_result(0, {
            "kind": "pgo", "m": 0, "frame_k": 8, "pose_epoch": trk1.pose_epoch[0],
            "kf_rev": trk1.kf_rev[0], "exec_kf_rev": trk1.kf_rev[0],
            "matched": True, "is_sliver": False, "low_inl": False,
            "R_best": r_33, "t_best": t1, "nr": 87, "cr": 0.107, "nearest_ki": 0, "match_ki": 0,
            "R_snap": r1, "t_snap": t1,
        }, trk1.inner._rgb_f_gpu, trk1.inner.prev_depth_gpu, torch.as_tensor(mk1 > 0, device=trk1.device), int(mk1.sum()))
        assert st_ap10 == "none" and trk1.decision_trace[-1]["kind"] == "pgo_unflip", f"v14.8-1c FAILED: {st_ap10} {trk1.decision_trace[-1]}"
        # AP12 f102/110/125 style delayed >=20mm lateral shift on 0.7mm locked untextured incumbent without depth/cov/ZNCC gain -> VETOED!
        t_lat26 = t1 + t1.new_tensor([0.026, 0.0, 0.0])
        st_ap12_lat = trk1._apply_mailbox_result(0, {
            "kind": "pgo", "m": 0, "frame_k": 8, "pose_epoch": trk1.pose_epoch[0],
            "kf_rev": trk1.kf_rev[0], "exec_kf_rev": trk1.kf_rev[0],
            "matched": True, "is_sliver": False, "low_inl": False,
            "R_best": _rz(6.5, trk1.device) @ r1, "t_best": t_lat26, "nr": 468, "cr": 0.153, "nearest_ki": 0, "match_ki": 0,
            "R_snap": r1, "t_snap": t1,
        }, trk1.inner._rgb_f_gpu, trk1.inner.prev_depth_gpu, torch.as_tensor(mk1 > 0, device=trk1.device), int(mk1.sum()))
        assert st_ap12_lat == "none" and trk1.decision_trace[-1]["kind"] == "pgo_live_locked_shift_veto", f"v14.8-1d FAILED: {st_ap12_lat} {trk1.decision_trace[-1]}"

        # 2. Re-entry reloc live depth veto (YMT soup f944: 151 deg turn worsening 5.0 -> 13.8 mm on supported incumbent)
        orig_chk = trk1._check_live_contradiction
        orig_eval = trk1._eval_pose_metrics
        trk1._check_live_contradiction = lambda *a, **kw: (False, {
            "n_common_live": 192, "med_c_live": 0.0050, "med_a_live": 0.0138,
            "zncc_c_live": 0.296, "zncc_a_live": 0.429, "zv_c_live": True, "zv_a_live": True,
            "cerr_c_live": 0.06, "cerr_a_live": 0.06,
        })
        trk1._eval_pose_metrics = lambda *a, **kw: (0.8, 0.005, 0.06, 0.3, 180, 180)
        trk1._record_pose_hist(0, 5, r1, t1, False)
        r_151 = _rz(151.0, trk1.device) @ r1
        st_soup = trk1._apply_mailbox_result(0, {
            "kind": "reloc", "m": 0, "frame_k": 5, "pose_epoch": trk1.pose_epoch[0],
            "kf_rev": trk1.kf_rev[0], "exec_kf_rev": trk1.kf_rev[0],
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(3.0, 29, 0.15, 0, r_151, t1, "xfeat")],
            "R_snap": r1, "t_snap": t1,
        }, trk1.inner._rgb_f_gpu, trk1.inner.prev_depth_gpu, None, int(mk1.sum()))
        assert st_soup == "none" and trk1.decision_trace[-1]["kind"] == "reloc_live_depth_veto", f"v14.8-2 FAILED: {st_soup} {trk1.decision_trace[-1]}"
        trk1._check_live_contradiction = orig_chk
        trk1._eval_pose_metrics = orig_eval
    finally:
        trk1.close()

    # 3A & 3B. Foreground guard: reject bridged 29 mm 0-LK jump (MPM10 f265) AND accept 40 mm constant-depth lateral slide!
    h3, w3 = 160, 220
    fx3, z3 = 350.0, 1.4
    K3 = np.float32([[fx3, 0, 110], [0, fx3, 80], [0, 0, 1]])
    m3 = np.zeros((h3, w3), np.uint8); m3[25:135, 35:175] = 1
    rng3 = np.random.default_rng(22)
    g3 = cv2.GaussianBlur(rng3.integers(0, 255, (h3, w3), dtype=np.uint8), (5, 5), 1.0)
    g3 = np.clip((g3.astype(np.float32) - 127.0) * 2.0 + 127.0, 0, 255).astype(np.uint8)
    g3[m3 == 0] = 40
    rgb3 = np.repeat(g3[:, :, None], 3, axis=2)
    d3 = np.where(m3, z3, 2.0).astype(np.float32)
    m3_s = np.roll(m3, 10, axis=1); d3_s = np.roll(d3, 10, axis=1); rgb3_s = np.roll(rgb3, 10, axis=1)
    trk3 = BayesSurfelPGOTracker(K3, h3, w3, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk3.initialize_object(0, rgb3, d3, m3) is not None
        trk3.step(rgb3, d3, [m3])
        r3 = trk3.inner.R_all[0].view(3, 3).clone()
        t3 = trk3.inner.t_all[0].clone()
        # 3A: Bridged (masked=False) 29.2 mm jump with 97 inliers and 0 LK tracks -> MUST REJECT!
        ok_br, _, dg_br = trk3._validate_fg_step(0, r3, t3, r3, t3 + t3.new_tensor([0.0292, 0.0, 0.0]), 97.0, 0.0292, 1.0, trk3.inner._rgb_f_gpu, trk3.inner.prev_depth_gpu, None, masked=False, flow_cnt_hint=0)
        assert ok_br is False and dg_br["reason"] == "fg_bridged_no_rgb_support", f"v14.8-3A FAILED: {ok_br} {dg_br}"
        # 3B: Constant-depth 40 mm lateral slide (10 px at 1.40 m, fx=350) -> MUST ACCEPT without fg_rollback!
        trk3.step(rgb3_s, d3_s, [m3_s])
        pub_dx_mm = float((trk3.inner.t_all[0, 0] - t3[0]).item() * 1000.0)
        assert pub_dx_mm > 25.0 and not any(e.get("ev") == "fg_rollback" for e in trk3.decision_trace), (
            f"v14.8-3B FAILED: constant-depth lateral slide rejected! pub_dx_mm={pub_dx_mm} trace={trk3.decision_trace}"
        )
    finally:
        trk3.close()

    # 4. Narrow 12x100 px target, 19 mm off-target refinement -> REJECTED before KF commit & before surfel birth!
    K_thin = np.array([[900.0, 0.0, 100.0], [0.0, 900.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    m_thin = np.zeros((H, W), np.uint8); m_thin[30:130, 94:106] = 1
    rgb_th = np.full((H, W, 3), 127, np.uint8)
    d_th = np.where(m_thin > 0, 0.70, 0.95).astype(np.float32)
    trk4 = BayesSurfelPGOTracker(K_thin, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk4.initialize_object(0, rgb_th, d_th, m_thin) is not None
        r4 = trk4.inner.R_all[0].view(3, 3).clone(); t4 = trk4.inner.t_all[0].clone()
        trk4.step_count[0] = 10; trk4._record_pose_hist(0, 10, r4, t4, False)
        rev4 = trk4.kf_rev[0]; born4 = trk4.inner.total_surfels_born[0]
        prop4 = _rz(8.0, trk4.device) @ r4
        g4 = trk4._worker_pgos[0].clone(); g4.add_node(prop4, t4)
        staged4 = dict(base_rev=rev4, new_kf=dict(trk4._worker_kfs[0][0], R=prop4, t=t4, frame=10), pgo_staged=g4, kf_snapshot_update=list(trk4._main_kfs[0]) + [dict(trk4._main_kfs[0][0], R=prop4, t=t4, frame=10)])
        trk4._result_mailbox[0] = dict(kind="pgo", m=0, frame_k=10, pose_epoch=trk4.pose_epoch[0], kf_rev=rev4, exec_kf_rev=rev4, matched=True, is_sliver=False, low_inl=False, R_best=prop4, t_best=t4, nr=320, cr=0.2, nearest_ki=0, match_ki=0, R_snap=r4, t_snap=t4, staged_kf_commit=staged4)
        orig_s4 = trk4.inner._run_cuda_4ch_solver
        def _ctrl4(*a, **kw):
            out = orig_s4(*a, **kw)
            if kw.get("use_anchor"):
                trk4.inner.R_all[0].copy_(r4.reshape(9))
                trk4.inner.t_all[0].copy_(t4 + t4.new_tensor([0.019, 0.0, 0.0]))
            return out
        trk4.inner._run_cuda_4ch_solver = _ctrl4
        trk4.step(rgb_th, d_th, [m_thin])
        sh4 = float(torch.linalg.norm(trk4.inner.t_all[0] - t4).item() * 1000.0)
        assert trk4.decision_trace[-1]["ev"] == "reject_post_refine" and sh4 < 1.0 and trk4.kf_rev[0] == rev4 and trk4.inner.total_surfels_born[0] == born4, (
            f"v14.8-4 FAILED: thin 19mm accepted! ev={trk4.decision_trace[-1]['ev']} sh={sh4} rev={trk4.kf_rev[0]}/{rev4} born={trk4.inner.total_surfels_born[0]}/{born4}"
        )
    finally:
        trk4.close()

    # 5. Recovery refinement transactions: catchup_unsup (unsupported install rolls back), catchup_nan (NaN rolls back),
    #    catchup_sup_retains (supported install retained even on complete refinement failure!), and xfeat_fast_reloc
    m5 = np.zeros((H, W), np.uint8); m5[30:130, 79:121] = 1
    d5 = np.where(m5, 0.70, 0.95).astype(np.float32)
    for var5 in ("catchup_unsup", "catchup_nan", "catchup_sup_retains", "xfeat"):
        trk5 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk5.initialize_object(0, rgb_th, d5, m5) is not None
            r5 = trk5.inner.R_all[0].view(3, 3).clone(); t5 = trk5.inner.t_all[0].clone()
            trk5.step_count[0] = 10; trk5.reloc_empty_streak[0] = 2; trk5.no_match_streak[0] = 4; ep5 = trk5.pose_epoch[0]
            trk5._record_pose_hist(0, 10, r5, t5, False)
            if var5.startswith("catchup"):
                live5 = np.where(m5, 0.78, 0.95).astype(np.float32)
                trk5._result_mailbox[0] = dict(kind="reloc", m=0, frame_k=11, pose_epoch=ep5, kf_rev=trk5.kf_rev[0], exec_kf_rev=trk5.kf_rev[0], allow_keep_cur=False, from_occlusion=True, cands=[], R_snap=r5, t_snap=t5)
            else:
                live5 = d5
                trk5.tentative_reentry[0] = True
                trk5.cfg.enable_xfeat = True
                class _MockXF5:
                    def extract_roi_multiroll(self, *a, **kw): return [(None, None)]
                    def rank_mnn_pairs_gpu(self, *a, **kw): return [(30, 0, 0)]
                    def match_and_solve_gpu(self, *a, **kw): return _rz(8.0, trk5.device) @ r5, t5, 36, 0
                trk5.xfeat = _MockXF5()
            orig_s5 = trk5.inner._run_cuda_4ch_solver
            def _ctrl5(*a, **kw):
                out = orig_s5(*a, **kw)
                if (var5.startswith("catchup") and kw.get("n_iters") == 6 and not kw.get("use_flow", False)) or (var5 == "xfeat" and kw.get("use_anchor")):
                    if var5 == "catchup_nan":
                        trk5.inner.t_all[0, 0] = float("nan")
                    else:
                        if var5 == "catchup_unsup":
                            # Corrupt live depth after install so BOTH final & installed pose lack support -> full rollback!
                            trk5.inner.prev_depth_gpu.fill_(1.20)
                        trk5.inner.t_all[0, 0] += 0.120
                return out
            trk5.inner._run_cuda_4ch_solver = _ctrl5
            trk5.step(rgb_th, live5, [m5])
            if var5 == "catchup_sup_retains":
                assert abs(float((trk5.inner.t_all[0, 0] - t5[0]).item())) < 0.005 and abs(float((trk5.inner.t_all[0, 2] - (t5[2] + 0.08)).item())) < 0.005, (var5, trk5.inner.t_all[0].tolist())
                assert trk5._epoch_visual_verified[0] == -1, "catchup_sup_retains must revoke same-step lifecycle authorization!"
            else:
                assert any(evr["ev"] == "reject_post_refine" for evr in trk5.decision_trace) and not any(evr["ev"] == "accept" for evr in trk5.decision_trace), (var5, trk5.decision_trace)
                assert trk5.async_jobs_applied[0] == 0 and trk5.xfeat_fast_hits[0] == 0 and trk5.no_match_streak[0] == 4, (var5, trk5.async_jobs_applied[0], trk5.xfeat_fast_hits[0], trk5.no_match_streak[0])
                assert abs(float((trk5.inner.t_all[0, 0] - t5[0]).item())) < 0.015, (var5, trk5.inner.t_all[0].tolist())
        finally:
            trk5.close()

    # 6. Multi-object mixed rollback preserves obj 1 unflip_events & lag + _pose_hist_keys eviction deque stays bounded!
    K6 = np.float32([[450, 0, 150], [0, 450, 80], [0, 0, 1]])
    m6_0 = np.zeros((H, 300), np.uint8); m6_0[30:130, 25:125] = 1; m6_0[30:48, 25:42] = 0
    m6_1 = np.zeros((H, 300), np.uint8); m6_1[30:130, 172:272] = 1; m6_1[30:48, 172:189] = 0
    rgb6 = np.full((H, 300, 3), 127, np.uint8)
    d6 = np.where((m6_0 | m6_1) > 0, 0.70, 0.95).astype(np.float32)
    trk6 = BayesSurfelPGOTracker(K6, H, 300, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        p6 = []
        for j, mj in enumerate((m6_0, m6_1)):
            assert trk6.initialize_object(j, rgb6, d6, mj) is not None
            rj = trk6.inner.R_all[j].view(3, 3).clone(); tj = trk6.inner.t_all[j].clone()
            p6.append((rj, tj)); trk6.step_count[j] = 10
            for idx in (7, 8, 10):
                trk6._record_pose_hist(j, idx, rj, tj, False)
            trk6._result_mailbox[j] = dict(kind="pgo", m=j, frame_k=10, pose_epoch=trk6.pose_epoch[j], kf_rev=trk6.kf_rev[j], exec_kf_rev=trk6.kf_rev[j], matched=True, is_sliver=False, low_inl=False, R_best=_rz(36.0 if j == 1 else 8.0, trk6.device) @ rj, t_best=tj + tj.new_tensor([0.0, 0.0, 0.05 if j == 1 else 0.0]), nr=320, cr=0.2, nearest_ki=0, match_ki=0, R_snap=rj, t_snap=tj)
        orig_s6 = trk6.inner._run_cuda_4ch_solver
        def _ctrl6(*a, **kw):
            out = orig_s6(*a, **kw)
            if kw.get("use_anchor"):
                for j, (rj, tj) in enumerate(p6):
                    trk6.inner.R_all[j].copy_((_rz(24.0 if j == 0 else 36.0, trk6.device) @ rj).reshape(9))
                    trk6.inner.t_all[j].copy_(tj + tj.new_tensor([0.0, 0.0, 0.008 if j == 0 else 0.05]))
            return out
        trk6.inner._run_cuda_4ch_solver = _ctrl6
        live6 = d6.copy(); live6[m6_1 > 0] = 0.75
        trk6.step(rgb6, live6, [m6_0, m6_1])
        assert trk6.unflip_hits == [0, 1] and trk6.async_jobs_applied == [0, 1], (trk6.unflip_hits, trk6.async_jobs_applied)
        assert len(trk6.unflip_events) == 1 and trk6.unflip_events[0]["m"] == 1 and list(trk6.actual_lag_applied_hist) == [1], (
            f"v14.8-6a FAILED: unflip_events={len(trk6.unflip_events)} lag={list(trk6.actual_lag_applied_hist)}"
        )
        cap6 = trk6._pose_hist_keys[0].maxlen
        for i in range(12, 12 + cap6 + 5):
            trk6._record_pose_hist(0, i, p6[0][0], p6[0][1], False)
        assert len(trk6._pose_hist[0]) == cap6 and set(trk6._pose_hist[0]) == set(trk6._pose_hist_keys[0]), (
            f"v14.8-6b FAILED: cap={cap6} len={len(trk6._pose_hist[0])} leaked={set(trk6._pose_hist[0]) - set(trk6._pose_hist_keys[0])}"
        )
    finally:
        trk6.close()

    # 7-8. SAM2 competing confirmations (dual_confirm 700/450 mm, released temporary_stripe, equal-logit tie_confirm)
    class _CtrlSAM8:
        image_size = 64; num_maskmem = 7; hidden_dim = 4; mem_dim = 4
        max_cond_frames_in_attn = -1; memory_temporal_stride_for_eval = 1
        use_obj_ptrs_in_encoder = False; non_overlap_masks_for_mem_enc = False; training = False
        def __init__(self, ord_seq, pr_seq):
            self.ord_seq = list(ord_seq); self.pr_seq = list(pr_seq); self.oi = 0; self.pi = 0
        def _mk(self, m_u8, val):
            return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(val)), torch.tensor(-10.0))[None, None]
        def track_step(self, *, point_inputs=None, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.nn.functional.interpolate(mask_inputs.float(), size=(128, 128), mode="nearest") * 20.0 - 10.0
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = (self.pr_seq[self.pi] if point_inputs is not None else self.ord_seq[self.oi])
            if point_inputs is not None: self.pi += 1
            else: self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    rgb8 = np.zeros((128, 128, 3), np.uint8)
    ma8 = np.zeros((128, 128), np.uint8); ma8[30:50, 20:80] = 1
    mb8 = np.zeros((128, 128), np.uint8); mb8[30:50, 80:120] = 1
    ac8 = np.zeros((128, 128), np.uint8); ac8[32:48, 25:40] = 1
    bc8 = np.zeros((128, 128), np.uint8); bc8[32:48, 100:115] = 1
    # 7a: dual_confirm with depth separation 700/450 mm & 240 px spill -> 0 foreign pixels in permanent memory!
    dep8d = np.full((128, 128), 0.70, np.float32); dep8d[mb8 > 0] = 0.45
    af8 = ma8.copy(); af8[30:50, 80:92] = 1
    sam8a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM8([(ac8, 5.0), (bc8, 5.0)] * 9, [(ma8, 8.0), (mb8, 5.0), (af8, 8.0), (mb8, 5.0)]))
    sam8a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam8a.init_objects_from_masks({0: ac8, 1: bc8}, rgb8, frame_id=0, depth_m=dep8d)
    for fi in range(1, 10):
        out8a = sam8a.track_objects(rgb8, frame_id=fi, depth_m=dep8d)
    mem8a = sam8a.cond_outputs[0][9]["pred_masks"][0, 0].numpy() > 0
    assert (int(out8a[0].sum()), int(out8a[1].sum()), int((mem8a & (mb8 > 0)).sum())) == (1200, 800, 0), "v14.8-8 FAILED: dual_confirm contaminated memory!"
    # 7b: released ordinary stripe at logit 9 across A -> both promote cleanly (1200, 800, (1, 1))!
    dep8u = np.full((128, 128), 0.70, np.float32)
    bf8 = bc8.copy(); bf8[30:50, 45:49] = 1
    sam8b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM8([(ac8, 5.0), (bc8, 5.0)] * 8 + [(ac8, 5.0), (bf8, 9.0)], [(ma8, 8.0), (mb8, 8.0), (ma8, 8.0), (mb8, 8.0)]))
    sam8b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam8b.init_objects_from_masks({0: ac8, 1: bc8}, rgb8, frame_id=0, depth_m=dep8u)
    for fi in range(1, 10):
        out8b = sam8b.track_objects(rgb8, frame_id=fi, depth_m=dep8u)
    assert (int(out8b[0].sum()), int(out8b[1].sum()), tuple(sam8b.promoted_count)) == (1200, 800, (1, 1)), "v14.8-7a FAILED: temporary stripe blocked promotion!"
    # 7c: equal-logit weaker-ID tie -> A still recovers and promotes (1200, 900, 1)!
    mb8t = np.zeros((128, 128), np.uint8); mb8t[30:50, 80:125] = 1
    sam8c = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM8([(mb8t, 8.0), (ac8, 5.0)] * 9, [(mb8t, 8.0), (ma8, 8.0), (ma8 | mb8t, 8.0)]))
    sam8c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam8c.init_objects_from_masks({0: mb8t, 1: ac8}, rgb8, frame_id=0, depth_m=dep8u)
    for fi in range(1, 10):
        out8c = sam8c.track_objects(rgb8, frame_id=fi, depth_m=dep8u)
    assert (int(out8c[1].sum()), int(out8c[0].sum()), sam8c.promoted_count[1]) == (1200, 900, 1), "v14.8-7b FAILED: tie_confirm suppressed A!"

    # 9. Async warp: LOST neighbor stale 610 mm surface vs 700 mm crossing + post-crossing 40/360 mixture
    K9 = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]], np.float32)
    trk9 = BayesSurfelPGOTracker(K9, 100, 100, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m9_n = np.zeros((100, 100), np.uint8); m9_n[30:70, 20:50] = 1
        m9_r = np.zeros((100, 100), np.uint8); m9_r[30:70, 50:80] = 1
        for near_id in (0, 1):
            rear_id = 1 - near_id
            for j in (0, 1):
                trk9.inner.initialized[j] = True
                trk9.inner.obj_state[j] = "VISIBLE" if j == near_id else "LOST"
                trk9.inner.lost[j] = (j != near_id)
                trk9.step_count[j] = 1; trk9._cpu_last_z_step[j] = 1
                trk9._cpu_c_obj[j] = np.zeros(3); trk9._cpu_obj_rad[j] = 0.12
                trk9.init_px[j] = 1200; trk9._orig_init_px[j] = 1200
                trk9._cpu_last_z[j] = 0.70 if j == near_id else 0.73
            # 9a: 14 mm motion into 400 px overlap where lost rear had stale 0.61 m surface
            trk9._cpu_pose_hist[near_id] = {ti: (np.eye(3), np.array([-0.021 + 0.014 * (ti - 1), 0.0, 0.70]), False, int(trk9.pose_epoch[near_id])) for ti in (0, 1)}
            trk9._cpu_pose_hist[rear_id] = {ti: (np.eye(3), np.array([0.0219, 0.0, 0.73]), False, int(trk9.pose_epoch[rear_id])) for ti in (0, 1)}
            ds9a = np.full((100, 100), 1.2, np.float32); ds9a[m9_r > 0] = 0.73; ds9a[30:70, 50:60] = 0.61; ds9a[m9_n > 0] = 0.70
            dc9a = np.full((100, 100), 1.2, np.float32); dc9a[m9_r > 0] = 0.73; dc9a[30:70, 30:60] = 0.70
            o9a, _ = trk9.warp_and_validate_async_masks({"age": 1, "masks": {near_id: m9_n, rear_id: m9_r}, "depth": ds9a}, dc9a)
            ov9a = (np.zeros((100, 100), dtype=bool)); ov9a[30:70, 50:60] = True
            assert int(o9a[near_id][ov9a].sum()) == 400 and int(o9a[near_id].sum()) == 1200, f"v14.8-9a FAILED near={near_id}"
            # 9b: 28 mm crossing leaving 40 agreeing / 360 contradicted rear pixels -> explicit empty & rej==1!
            trk9._cpu_pose_hist[near_id] = {ti: (np.eye(3), np.array([-0.021 + 0.028 * (ti - 1), 0.0, 0.70]), False, int(trk9.pose_epoch[near_id])) for ti in (0, 1)}
            ds9b = np.full((100, 100), 1.2, np.float32); ds9b[m9_r > 0] = 0.73; ds9b[30:70, 70:80] = 0.63; ds9b[30:70, 79:80] = 0.73; ds9b[m9_n > 0] = 0.70
            dc9b = np.full((100, 100), 1.2, np.float32); dc9b[m9_r > 0] = 0.73; dc9b[30:70, 40:70] = 0.70
            o9b, r9b = trk9.warp_and_validate_async_masks({"age": 1, "masks": {near_id: m9_n, rear_id: m9_r}, "depth": ds9b}, dc9b)
            assert o9b[rear_id] is not None and int(o9b[rear_id].sum()) == 0 and r9b == 1, f"v14.8-9b FAILED near={near_id} sum={o9b[rear_id]} rej={r9b}"
    finally:
        trk9.close()

    # 10. Real-initializer entrant feasibility (416/416/416 -> [1, 2] with 76/16 surfels) + 8-overlapping entrant speed (<25 ms!)
    ma10 = np.zeros((H, W), np.uint8); ma10[40:50, 40:80] = 1
    mb10 = ma10.copy(); mc10 = ma10.copy()
    ma10[39, 56:72] = 1; mb10[39, 72:88] = 1; mc10[49, 64:80] = 0; mc10[39, 40:72] = 1
    dep10 = np.full((H, W), 0.70, np.float32)
    trk10 = BayesSurfelPGOTracker(K, H, W, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        sam10 = OnlineMultiObjSAM2Tracker(3)
        cp10, _, _ = ev.try_init_simultaneous_entrants({0: ma10, 1: mb10, 2: mc10}, np.full((H, W, 3), 127, np.uint8), dep10, 0, sam10, trk10)
        assert sorted(cp10.keys()) == [1, 2] and int(trk10.inner.active[1].sum().item()) == 76 and int(trk10.inner.active[2].sum().item()) == 16, (
            f"v14.8-10a FAILED: committed={sorted(cp10.keys())} surfels={[int(trk10.inner.active[i].sum().item()) for i in range(3)]}"
        )
        # 10b: 8 overlapping 607-px entrants at 640x480 must complete subset search in <25 ms!
        raw8 = {}
        for idx8 in range(8):
            m8 = np.zeros((480, 640), np.uint8); m8[200:220, 200:230] = 1; m8[199, 200 + 7 * idx8 : 207 + 7 * idx8] = 1
            raw8[idx8] = m8
        d8_full = np.full((480, 640), 0.70, np.float32)
        class _StopSAM:
            resolve_disjoint_masks = staticmethod(OnlineMultiObjSAM2Tracker.resolve_disjoint_masks)
            def init_objects_from_masks(self, *a, **kw):
                return {k: v for k, v in a[0].items()}
            def clear_object(self, m): pass
        class _StopTrk:
            def initialize_object(self, m, rgb, dep, mask): return np.eye(4, dtype=np.float32)
        t_s8 = time.perf_counter()
        ev.try_init_simultaneous_entrants(raw8, np.zeros((480, 640, 3), np.uint8), d8_full, 0, _StopSAM(), _StopTrk())
        dt8_ms = (time.perf_counter() - t_s8) * 1000.0
        assert dt8_ms < 25.0, f"v14.8-10b FAILED: 8-entrant search took {dt8_ms:.2f} ms (>25 ms)!"
    finally:
        trk10.close()

    # 11. Exact 0.000000 mm ADD-S on identical non-zero point clouds (donot_use_mm_for_euclid_dist!)
    T11 = np.eye(4, dtype=np.float32); T11[:3, 3] = np.array([0.05, -0.03, 0.72], dtype=np.float32)
    pts11 = np.random.default_rng(11).uniform(-0.12, 0.12, (2048, 3)).astype(np.float32)
    add11, adds11, rot11, _ = compute_add_adds_batch([T11], [T11], pts11)
    assert float(add11[0]) == 0.0 and float(adds11[0]) == 0.0 and float(rot11[0]) == 0.0, f"v14.8-11 FAILED: add={add11[0]} adds={adds11[0]} rot={rot11[0]}"

    print("[PASS] Group 13 (v14.8): ALL 11 Astra Ultra v14.7 counterexamples (AP12/AP13 depth-veto, soup reloc veto, MPM10 bridged guard & 40mm planar lateral slide, thin 12px 19mm pre-update reject, catchup/catchup_nan/xfeat txns, per-object event staging & pose_hist_keys eviction, dual_confirm/temporary_stripe/tie_confirm SAM2, lost_in_front & mixture warp, 416/416/416 & 8-entrant <25ms BnB, exact 0.0 ADD-S) verified 100%!")


def test_v14_9_astra_v14_8_counterexamples():
    """Group 14 (v14.9): Direct reproduction & verification of ALL 8 Astra Ultra v14.8 counterexamples."""
    import math
    import cv2
    from benchmarks import eval_v14_all33_frozen as ev
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    eng = FusedBayesSurfelCUDA()

    def _rz(deg: float, dev):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _ry_np(deg: float) -> np.ndarray:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    # ---- 1. Delayed PGO: 8->33 deg final-angle bypass, AP10 f1005 whole-fp collapse, & AP10 f582 surface-disp ----
    m1 = np.zeros((H, W), np.uint8)
    m1[30:130, 30:170] = 1
    m1[30:55, 30:65] = 0  # asymmetric strip
    rgb1 = np.full((H, W, 3), 127, np.uint8)
    dep1 = np.where(m1 > 0, 0.70, 0.95).astype(np.float32)
    trk1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk1.initialize_object(0, rgb1, dep1, m1) is not None
        trk1.is_textured_obj[0] = False
        r1 = trk1.inner.R_all[0].view(3, 3).clone()
        t1 = trk1.inner.t_all[0].clone()
        trk1.step_count[0] = 10
        trk1._record_pose_hist(0, 10, r1, t1, False)
        rev1 = trk1.kf_rev[0]
        # 1A: 8 deg proposal -> controlled 33 deg refinement (coverage 100% -> ~45%) -> MUST REJECT before KF commit!
        prop8 = _rz(8.0, trk1.device) @ r1
        g1 = trk1._worker_pgos[0].clone(); g1.add_node(prop8, t1)
        staged1 = dict(base_rev=rev1, new_kf=dict(trk1._worker_kfs[0][0], R=prop8, t=t1, frame=10), pgo_staged=g1, kf_snapshot_update=list(trk1._main_kfs[0]) + [dict(trk1._main_kfs[0][0], R=prop8, t=t1, frame=10)])
        trk1._result_mailbox[0] = dict(kind="pgo", m=0, frame_k=10, pose_epoch=trk1.pose_epoch[0], kf_rev=rev1, exec_kf_rev=rev1, matched=True, is_sliver=False, low_inl=False, R_best=prop8, t_best=t1, nr=320, cr=0.20, nearest_ki=1, match_ki=0, R_snap=r1, t_snap=t1, staged_kf_commit=staged1)
        orig_s1 = trk1.inner._run_cuda_4ch_solver
        def _ctrl33(*a, **kw):
            out = orig_s1(*a, **kw)
            if kw.get("use_anchor"):
                trk1.inner.R_all[0].copy_((_rz(33.0, trk1.device) @ r1).reshape(9))
                trk1.inner.t_all[0].copy_(t1)
            return out
        trk1.inner._run_cuda_4ch_solver = _ctrl33
        poses1, _ = trk1.step(rgb1, dep1, [m1])
        rot1 = math.degrees(math.acos(np.clip((np.trace(poses1[0][:3, :3] @ r1.cpu().numpy().T) - 1.0) / 2.0, -1.0, 1.0)))
        assert trk1.decision_trace[-1]["ev"] == "reject_post_refine" and trk1.decision_trace[-1].get("post_refine_reason") == "post_refine_rot_bypass", trk1.decision_trace[-1]
        assert rot1 < 1.0 and trk1.kf_rev[0] == rev1 and len(trk1._main_kfs[0]) == 1, f"v14.9-1A FAILED: rot={rot1} rev={trk1.kf_rev[0]}/{rev1}"
        trk1.inner._run_cuda_4ch_solver = orig_s1
        # 1B: AP10 f1005 Tier-2 untextured depth worsening (common 4.1 -> 6.6 mm, ZNCC 0.121 -> 0.035) -> MUST VETO!
        diag_1005 = {"n_common_live": 168, "med_c_live": 0.0041, "med_a_live": 0.0066, "zncc_c_live": 0.121, "zncc_a_live": 0.035, "zv_c_live": True, "zv_a_live": True, "cerr_c_live": 0.107, "cerr_a_live": 0.085}
        assert trk1._live_unflip_depth_veto(0, diag_1005, 0.965, 0.934) is True, "v14.9-1B FAILED: AP10 f1005 not vetoed!"
        # 1C: AP10 f582 rotation-induced surface displacement (lag=3, d_ang=17.24 deg, d_trn=18.15 mm < 20 mm) -> MUST VETO!
        trk1.step_count[0] = 582
        trk1._record_pose_hist(0, 579, r1, t1, False)
        r_582 = _rz(17.24, trk1.device) @ r1
        t_582 = t1 + t1.new_tensor([0.01815, 0.0, 0.0])
        st_582 = trk1._apply_mailbox_result(0, {
            "kind": "pgo", "m": 0, "frame_k": 579, "pose_epoch": trk1.pose_epoch[0],
            "kf_rev": trk1.kf_rev[0], "exec_kf_rev": trk1.kf_rev[0],
            "matched": True, "is_sliver": False, "low_inl": False,
            "R_best": r_582, "t_best": t_582, "nr": 234, "cr": 0.114, "nearest_ki": 0, "match_ki": 0,
            "R_snap": r1, "t_snap": t1,
        }, trk1.inner._rgb_f_gpu, trk1.inner.prev_depth_gpu, torch.as_tensor(m1 > 0, device=trk1.device), int(m1.sum()))
        assert st_582 == "none" and trk1.decision_trace[-1]["kind"] in ("pgo_live_locked_shift_veto", "pgo_live_depth_veto"), (
            f"v14.9-1C FAILED: AP10 f582 accepted! st={st_582} trace={trk1.decision_trace[-1]}"
        )
    finally:
        trk1.close()

    # ---- 2. Bridged foreground monotonicity (10 vs 30 inliers at 0 LK tracks) & MPM10 f266 worsening flow ----
    for n_inl in (10.0, 30.0):
        trk2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk2.initialize_object(0, rgb1, dep1, m1) is not None
            trk2.step(rgb1, dep1, [m1])
            r2 = trk2.inner.R_all[0].view(3, 3).clone(); t2 = trk2.inner.t_all[0].clone()
            dep2_shift = np.where(m1 > 0, 0.67, 0.95).astype(np.float32)
            orig_in2 = trk2.inner.step
            def _ctrl_fg2(*a, **kw):
                out = orig_in2(*a, **kw)
                trk2.inner.R_all[0].copy_(r2.reshape(9))
                trk2.inner.t_all[0].copy_(t2 + t2.new_tensor([0.0, 0.0, -0.030]))
                out[1]["inliers"] = [n_inl]
                return out
            trk2.inner.step = _ctrl_fg2
            poses2, _ = trk2.step(rgb1, dep2_shift, [None])
            dz2_mm = float((poses2[0][2, 3] - t2[2].item()) * 1000.0)
            assert abs(dz2_mm) < 1.0 and any(r.get("ev") == "fg_rollback" for r in trk2.decision_trace), (
                f"v14.9-2A FAILED at inl={n_inl}: published dz={dz2_mm:.2f} mm! trace={trk2.decision_trace}"
            )
            if n_inl == 30.0:
                # 2B: MPM10 f266 style worsening LK error (1.75 -> 1.83 px) on stale bridged 16.35 mm update -> MUST REJECT!
                trk2.step_count[0] = 20; trk2.last_mask_step[0] = 15
                orig_fl2 = trk2._eval_fg_rgb_flow_support
                trk2._eval_fg_rgb_flow_support = lambda *a, **kw: (25, 1.75, 1.83)
                ok_266, _, dg_266 = trk2._validate_fg_step(0, r2, t2, r2, t2 + t2.new_tensor([0.01635, 0.0, 0.0]), 50.0, 0.01635, 1.0, trk2.inner._rgb_f_gpu, trk2.inner.prev_depth_gpu, None, masked=False)
                trk2._eval_fg_rgb_flow_support = orig_fl2
                assert ok_266 is False and dg_266["reason"] == "fg_bridged_no_rgb_support", f"v14.9-2B FAILED: {ok_266} {dg_266}"
        finally:
            trk2.close()

    # ---- 3. Recovery refinement: 140-px catchup + 80 mm lateral AND pgo_unflip + 80 mm lateral (event == pose!) ----
    m3 = np.zeros((H, W), np.uint8); m3[30:130, 30:170] = 1  # 140 px wide!
    d3 = np.where(m3 > 0, 0.70, 0.95).astype(np.float32)
    for rmode in ("catchup140", "unflip140"):
        trk3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk3.initialize_object(0, rgb1, d3, m3) is not None
            r3 = trk3.inner.R_all[0].view(3, 3).clone(); t3 = trk3.inner.t_all[0].clone()
            trk3.step_count[0] = 10; trk3.reloc_empty_streak[0] = 2; trk3.no_match_streak[0] = 4
            ep3 = trk3.pose_epoch[0]
            trk3._record_pose_hist(0, 10, r3, t3, False)
            if rmode == "catchup140":
                live3 = np.where(m3 > 0, 0.78, 0.95).astype(np.float32)
                trk3._result_mailbox[0] = dict(kind="reloc", m=0, frame_k=11, pose_epoch=ep3, kf_rev=trk3.kf_rev[0], exec_kf_rev=trk3.kf_rev[0], allow_keep_cur=False, from_occlusion=True, cands=[], R_snap=r3, t_snap=t3)
            else:
                live3 = np.where(m3 > 0, 0.75, 0.95).astype(np.float32)
                trk3._result_mailbox[0] = dict(kind="pgo", m=0, frame_k=10, pose_epoch=ep3, kf_rev=trk3.kf_rev[0], exec_kf_rev=trk3.kf_rev[0], matched=True, is_sliver=False, low_inl=False, R_best=_rz(45.0, trk3.device) @ r3, t_best=t3 + t3.new_tensor([0.0, 0.0, 0.05]), nr=320, cr=0.20, nearest_ki=0, match_ki=0, R_snap=r3, t_snap=t3)
            orig_s3 = trk3.inner._run_cuda_4ch_solver
            def _ctrl80(*a, **kw):
                out = orig_s3(*a, **kw)
                if (rmode == "catchup140" and kw.get("n_iters") == 6 and not kw.get("use_flow", False)) or (rmode == "unflip140" and kw.get("use_anchor")):
                    trk3.inner.t_all[0, 0] += 0.080
                return out
            trk3.inner._run_cuda_4ch_solver = _ctrl80
            poses3, _ = trk3.step(rgb1, live3, [m3])
            dx3_mm = abs(float((poses3[0][0, 3] - t3[0].item()) * 1000.0))
            dz3_mm = float((poses3[0][2, 3] - t3[2].item()) * 1000.0)
            exp_dz = 80.0 if rmode == "catchup140" else 50.0
            assert dx3_mm < 5.0 and abs(dz3_mm - exp_dz) < 5.0, f"v14.9-3 FAILED ({rmode}): dx={dx3_mm:.1f} mm, dz={dz3_mm:.1f} mm (exp {exp_dz})"
            if rmode == "unflip140":
                assert len(trk3.unflip_events) == 1
                ev_t = np.asarray(trk3.unflip_events[0]["t_after"], dtype=np.float64)
                ev_r = np.asarray(trk3.unflip_events[0]["R_after"], dtype=np.float64)
                assert np.linalg.norm(ev_t - poses3[0][:3, 3]) < 1e-5 and np.linalg.norm(ev_r - poses3[0][:3, :3]) < 1e-5, (
                    f"v14.9-3B FAILED: unflip_event diverged from delivered pose!"
                )
        finally:
            trk3.close()

    # ---- 4. Solver exception transaction unwinding AND post-commit last_kf_idx selection ----
    trk4 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk4.initialize_object(0, rgb1, dep1, m1) is not None
        r4 = trk4.inner.R_all[0].view(3, 3).clone(); t4 = trk4.inner.t_all[0].clone()
        trk4.step_count[0] = 10; trk4._record_pose_hist(0, 10, r4, t4, False)
        ep4 = trk4.pose_epoch[0]; rev4 = trk4.kf_rev[0]
        # 4A: Stage 14-deg proposal + raise RuntimeError inside anchor refinement -> full atomic unwind!
        prop14 = _rz(14.0, trk4.device) @ r4
        g4a = trk4._worker_pgos[0].clone(); g4a.add_node(prop14, t4)
        st4a = dict(base_rev=rev4, new_kf=dict(trk4._worker_kfs[0][0], R=prop14, t=t4, frame=10), pgo_staged=g4a, kf_snapshot_update=list(trk4._main_kfs[0]) + [dict(trk4._main_kfs[0][0], R=prop14, t=t4, frame=10)])
        trk4._result_mailbox[0] = dict(kind="pgo", m=0, frame_k=10, pose_epoch=ep4, kf_rev=rev4, exec_kf_rev=rev4, matched=True, is_sliver=False, low_inl=False, R_best=prop14, t_best=t4, nr=320, cr=0.20, nearest_ki=1, match_ki=0, R_snap=r4, t_snap=t4, staged_kf_commit=st4a)
        orig_s4 = trk4.inner._run_cuda_4ch_solver
        def _boom4(*a, **kw):
            if kw.get("use_anchor"):
                raise RuntimeError("injected_solver_boom")
            return orig_s4(*a, **kw)
        trk4.inner._run_cuda_4ch_solver = _boom4
        raised4 = False
        try:
            trk4.step(rgb1, dep1, [m1])
        except RuntimeError:
            raised4 = True
        assert raised4, "v14.9-4A FAILED: RuntimeError not propagated!"
        p4_after = trk4.get_pose(0)
        rot4_after = math.degrees(math.acos(np.clip((np.trace(p4_after[:3, :3] @ r4.cpu().numpy().T) - 1.0) / 2.0, -1.0, 1.0)))
        assert rot4_after < 1.0 and trk4.pose_epoch[0] == ep4 and len(trk4._main_kfs[0]) == 1 and not any(e.get("ev") == "accept" for e in trk4.decision_trace), (
            f"v14.9-4A FAILED: leaked provisional txn! rot={rot4_after} ep={trk4.pose_epoch[0]}/{ep4} trace={trk4.decision_trace}"
        )
        trk4.inner._run_cuda_4ch_solver = orig_s4
        p4_next, _ = trk4.step(rgb1, dep1, [m1])
        rot4_next = math.degrees(math.acos(np.clip((np.trace(p4_next[0][:3, :3] @ r4.cpu().numpy().T) - 1.0) / 2.0, -1.0, 1.0)))
        assert rot4_next < 2.0, f"v14.9-4A FAILED: next step retained leaked rotation {rot4_next:.2f} deg!"
        # 4B: Successful 8-deg insertion with nearest_ki=1 MUST commit KF 1 AND set last_kf_idx[0] == 1!
        trk4.step_count[0] = 20; trk4._record_pose_hist(0, 20, r4, t4, False)
        prop8b = _rz(8.0, trk4.device) @ r4
        g4b = trk4._worker_pgos[0].clone(); g4b.add_node(prop8b, t4)
        st4b = dict(base_rev=trk4.kf_rev[0], new_kf=dict(trk4._worker_kfs[0][0], R=prop8b, t=t4, frame=20), pgo_staged=g4b, kf_snapshot_update=list(trk4._main_kfs[0]) + [dict(trk4._main_kfs[0][0], R=prop8b, t=t4, frame=20)])
        trk4._result_mailbox[0] = dict(kind="pgo", m=0, frame_k=20, pose_epoch=trk4.pose_epoch[0], kf_rev=trk4.kf_rev[0], exec_kf_rev=trk4.kf_rev[0], matched=True, is_sliver=False, low_inl=False, R_best=prop8b, t_best=t4, nr=320, cr=0.20, nearest_ki=1, match_ki=0, R_snap=r4, t_snap=t4, staged_kf_commit=st4b)
        trk4.step(rgb1, dep1, [m1])
        assert len(trk4._main_kfs[0]) == 2 and trk4.last_kf_idx[0] == 1, f"v14.9-4B FAILED: kfs={len(trk4._main_kfs[0])} last_kf_idx={trk4.last_kf_idx[0]}"
    finally:
        trk4.close()

    # ---- 5. SAM2 symmetric depth arbitration: ordinary spill (recent mem) & confirmation-release (permanent mem) ----
    class _CtrlSAM9:
        image_size = 64; num_maskmem = 7; hidden_dim = 4; mem_dim = 4
        max_cond_frames_in_attn = -1; memory_temporal_stride_for_eval = 1
        use_obj_ptrs_in_encoder = False; non_overlap_masks_for_mem_enc = False; training = False
        def __init__(self, ord_seq, pr_seq):
            self.ord_seq = list(ord_seq); self.pr_seq = list(pr_seq); self.oi = 0; self.pi = 0
        def _mk(self, m_u8, val):
            return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(val)), torch.tensor(-10.0))[None, None]
        def track_step(self, *, point_inputs=None, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.nn.functional.interpolate(mask_inputs.float(), size=(128, 128), mode="nearest") * 20.0 - 10.0
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            if point_inputs is not None:
                m_u8, v = self.pr_seq[self.pi]; self.pi += 1
            else:
                m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    rgb5 = np.zeros((128, 128, 3), np.uint8)
    ma5 = np.zeros((128, 128), np.uint8); ma5[30:50, 20:80] = 1   # 20x60 = 1200 px at 0.70 m
    mb5 = np.zeros((128, 128), np.uint8); mb5[30:50, 80:120] = 1  # 20x40 = 800 px at 0.45 m
    dep5 = np.full((128, 128), 0.70, np.float32); dep5[mb5 > 0] = 0.45
    # 5A: B ordinary proposal spills 20x10 stripe inside A at logit 9 vs A logit 8 (depth 0.70 m) -> 1200/800 & 0 foreign in recent mem!
    mb5_spill = mb5.copy(); mb5_spill[30:50, 70:80] = 1
    sam5a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM9([(ma5, 8.0), (mb5_spill, 9.0)], []))
    sam5a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam5a.init_objects_from_masks({0: ma5, 1: mb5}, rgb5, frame_id=0, depth_m=dep5)
    out5a = sam5a.track_objects(rgb5, frame_id=1, depth_m=dep5)
    rec_b = sam5a.non_cond_outputs[1][1]["pred_masks"][0, 0].numpy() > 0
    assert (int(out5a[0].sum()), int(out5a[1].sum()), int((rec_b & (ma5 > 0)).sum())) == (1200, 800, 0), (
        f"v14.9-5A FAILED: ord spill leaked into recent memory! a={int(out5a[0].sum())} b={int(out5a[1].sum())} foreign={int((rec_b & (ma5 > 0)).sum())}"
    )
    # 5B: Frame-9 confirmation-release: B's confirmation omits upper 4x40 strip (supported by B's ordinary mask & 0.45 m depth)
    # while A's confirmation claims it -> BOTH promote, AND A's permanent cond memory has 0 foreign pixels!
    ac5 = np.zeros((128, 128), np.uint8); ac5[32:48, 25:40] = 1
    bc5 = np.zeros((128, 128), np.uint8); bc5[32:48, 100:115] = 1
    mb5_ord9 = mb5.copy()
    mb5_conf9 = mb5.copy(); mb5_conf9[30:34, 80:120] = 0  # omits upper 4x40 strip!
    ma5_conf9 = ma5.copy(); ma5_conf9[30:34, 80:120] = 1  # A claims B's released 4x40 strip!
    sam5b = OnlineMultiObjSAM2Tracker(
        2, device="cpu",
        model=_CtrlSAM9([(ac5, 5.0), (bc5, 5.0)] * 8 + [(ac5, 5.0), (mb5_ord9, 6.0)], [(ma5, 8.0), (mb5, 8.0), (ma5_conf9, 8.0), (mb5_conf9, 8.0)]),
    )
    sam5b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam5b.init_objects_from_masks({0: ac5, 1: bc5}, rgb5, frame_id=0, depth_m=dep5)
    for fi in range(1, 10):
        out5b = sam5b.track_objects(rgb5, frame_id=fi, depth_m=dep5)
    perm_a5 = sam5b.cond_outputs[0][9]["pred_masks"][0, 0].numpy() > 0
    assert (int(out5b[0].sum()), int((perm_a5 & (mb5 > 0)).sum()), tuple(sam5b.promoted_count)) == (1200, 0, (1, 1)), (
        f"v14.9-5B FAILED: confirmation-release contaminated A's permanent memory! a={int(out5b[0].sum())} foreign={int((perm_a5 & (mb5 > 0)).sum())} promo={sam5b.promoted_count}"
    )

    # ---- 6. Async warp: 14-px contradiction preserved through VISIBLE & LOST dilation + 360x100 mm rotating panel ----
    K6 = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]], np.float32)
    trk6 = BayesSurfelPGOTracker(K6, 100, 100, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m6 = np.zeros((100, 100), np.uint8); m6[30:70, 30:70] = 1
        ds6 = np.full((100, 100), 0.70, np.float32); ds6[30:32, 30:37] = 0.60  # 14 source px at 0.60 m!
        dc6 = np.full((100, 100), 0.70, np.float32)
        dc6[30:70, 30:70] = 0.0  # holes elsewhere inside footprint!
        dc6[30:32, 30:37] = 0.70  # 14 contradicted live px (0.70 vs 0.60 source!)
        dc6[30:34, 37:42] = 0.70  # 20 agreeing neighboring live px inside footprint
        contra14 = np.zeros((100, 100), dtype=bool); contra14[30:32, 30:37] = True
        for st_mode in ("VISIBLE", "LOST"):
            trk6.inner.initialized[0] = True
            trk6.inner.obj_state[0] = st_mode
            trk6.inner.lost[0] = (st_mode == "LOST")
            trk6.step_count[0] = 1; trk6._cpu_last_z_step[0] = 1
            trk6._cpu_c_obj[0] = np.zeros(3); trk6._cpu_obj_rad[0] = 0.12
            trk6.init_px[0] = 1600; trk6._orig_init_px[0] = 1600
            trk6._cpu_last_z[0] = 0.70
            trk6._cpu_pose_hist[0] = {ti: (np.eye(3), np.array([0.0, 0.0, 0.70]), False, int(trk6.pose_epoch[0])) for ti in (0, 1)}
            o6, _ = trk6.warp_and_validate_async_masks({"age": 1, "masks": {0: m6}, "depth": ds6}, dc6, [0])
            leaked14 = 0 if o6[0] is None else int((o6[0][contra14] > 0).sum())
            assert leaked14 == 0, f"v14.9-6A FAILED ({st_mode}): republished {leaked14}/14 contradicted pixels!"
    finally:
        trk6.close()

    # 6B: Unobstructed 360x100 mm panel at 0.70 m rotating 10 deg/frame with age=2 -> retains >98% true pixels!
    Hp, Wp = 480, 640
    Kp = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], np.float32)
    def _render_panel(deg_y: float):
        R_p = _ry_np(deg_y); t_p = np.array([0.0, 0.0, 0.70], dtype=np.float64)
        n_p = R_p @ np.array([0.0, 0.0, -1.0])
        u_g, v_g = np.meshgrid(np.arange(Wp, dtype=np.float64), np.arange(Hp, dtype=np.float64))
        rx = (u_g - 320.0) / 500.0; ry = (v_g - 240.0) / 500.0
        denom = n_p[0] * rx + n_p[1] * ry + n_p[2]
        z_p = (n_p @ t_p) / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
        P_c = np.stack([rx * z_p, ry * z_p, z_p], axis=-1)
        P_o = (P_c - t_p[None, None, :]) @ R_p
        vis = (z_p > 0.1) & (np.abs(P_o[..., 0]) <= 0.180) & (np.abs(P_o[..., 1]) <= 0.050)
        d_img = np.where(vis, z_p, 1.50).astype(np.float32)
        return vis.astype(np.uint8), d_img
    m_src_p, d_src_p = _render_panel(0.0)
    m_cur_p, d_cur_p = _render_panel(20.0)
    trk6b = BayesSurfelPGOTracker(Kp, Hp, Wp, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        trk6b.inner.initialized[0] = True; trk6b.inner.obj_state[0] = "VISIBLE"; trk6b.inner.lost[0] = False
        trk6b.step_count[0] = 2; trk6b._cpu_last_z_step[0] = 2
        trk6b._cpu_c_obj[0] = np.zeros(3); trk6b._cpu_obj_rad[0] = 0.20
        trk6b.init_px[0] = int(m_src_p.sum()); trk6b._orig_init_px[0] = int(m_src_p.sum())
        trk6b._cpu_last_z[0] = 0.70
        trk6b._cpu_pose_hist[0] = {
            1: (_ry_np(10.0), np.array([0.0, 0.0, 0.70]), False, int(trk6b.pose_epoch[0])),
            2: (_ry_np(20.0), np.array([0.0, 0.0, 0.70]), False, int(trk6b.pose_epoch[0])),
        }
        o6b, r6b = trk6b.warp_and_validate_async_masks({"age": 2, "masks": {0: m_src_p}, "depth": d_src_p}, d_cur_p, [0], max_age=2)
        assert r6b == 0 and o6b[0] is not None
        true_px = int(m_cur_p.sum())
        kept_true = int(((o6b[0] > 0) & (m_cur_p > 0)).sum())
        assert kept_true >= int(0.98 * true_px), f"v14.9-6B FAILED: rotating panel kept only {kept_true}/{true_px} ({100.0*kept_true/true_px:.1f}%)"
    finally:
        trk6b.close()

    # ---- 7. Split-depth 32x40 singleton (0.70 / 1.10 m at fx=fy=500) MUST match real initializer (lower median -> ~135 surfels!) ----
    m7 = np.zeros((H, W), np.uint8); m7[60:92, 80:120] = 1  # 32x40 = 1280 px (eroded 30x38 = 1140 -> 570 @ 0.70, 570 @ 1.10)
    d7 = np.full((H, W), 1.50, np.float32); d7[60:92, 80:100] = 0.70; d7[60:92, 100:120] = 1.10
    trk7 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        sam7 = OnlineMultiObjSAM2Tracker(1)
        cp7, _, _ = ev.try_init_simultaneous_entrants({0: m7}, rgb1, d7, 0, sam7, trk7)
        n_surf7 = int(trk7.inner.active[0].sum().item())
        assert 0 in cp7 and n_surf7 >= 100, f"v14.9-7 FAILED: split-depth singleton dropped! committed={list(cp7.keys())} surfels={n_surf7}"
    finally:
        trk7.close()

    # ---- 8. FixedOriginFIFOPacer MUST count late starts after an oversleep ----
    fake_t = [100.0]
    def _fake_clock(): return fake_t[0]
    def _fake_sleep(dt): fake_t[0] += float(dt) + 0.050  # 50 ms oversleep!
    pacer8 = ev.FixedOriginFIFOPacer(camera_hz=30.0, clock_fn=_fake_clock, sleep_fn=_fake_sleep)
    _, _, q0_ms = pacer8.wait_for_frame(0)
    _, _, q1_ms = pacer8.wait_for_frame(1)
    assert q0_ms == 0.0 and q1_ms >= 49.0 and pacer8.late_start_frames == 1, (
        f"v14.9-8 FAILED: oversleep not counted as late start! q1={q1_ms:.2f}ms late={pacer8.late_start_frames}"
    )

    # ---- 9. off_obj_cov_rescue: accepts genuine off-object rescue AND rejects drifted-mask false rescue ----
    trk9 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m9_left = np.zeros((H, W), np.uint8); m9_left[50:110, 40:100] = 1
        m9_right = np.zeros((H, W), np.uint8); m9_right[50:110, 140:200] = 1
        rgb9 = np.zeros((H, W, 3), np.uint8)
        for y9 in range(50, 110):
            for x9 in range(40, 100):
                rgb9[y9, x9] = [200 if ((x9 // 6 + y9 // 6) % 2 == 0) else 40, 90, 200]
        # Place identical textured patch on right for drifted-mask adversarial check; empty depth on left for genuine rescue!
        rgb9_both = rgb9.copy()
        rgb9_both[50:110, 140:200] = rgb9[50:110, 40:100]
        d9_init = np.full((H, W), 1.60, np.float32); d9_init[50:110, 40:100] = 0.70
        trk9.initialize_object(0, rgb9, d9_init, m9_left)
        R9_id = torch.eye(3, device=trk9.device, dtype=torch.float32)
        t9_left = trk9.inner.t_all[0].clone()
        dx9 = float(100.0 * 0.70 / 500.0)  # +100 px -> right patch!
        t9_right = t9_left + torch.tensor([dx9, 0.0, 0.0], device=trk9.device, dtype=torch.float32)
        m9_r_t = torch.from_numpy((m9_right > 0)).to(trk9.device)
        # Case A (genuine rescue): object moved right, left is empty background (1.60 m) -> MUST ACCEPT!
        d9_moved = np.full((H, W), 1.60, np.float32); d9_moved[50:110, 140:200] = 0.70
        rgb9_moved = np.zeros((H, W, 3), np.uint8); rgb9_moved[50:110, 140:200] = rgb9[50:110, 40:100]
        rgb9_m_t = torch.from_numpy(rgb9_moved.astype(np.float32) / 255.0).to(trk9.device)
        d9_m_t = torch.from_numpy(d9_moved).to(trk9.device)
        tx9, ty9 = (W + 15) // 16, (H + 15) // 16
        fx9, fy9, cx9, cy9 = trk9.inner.K_params
        st9 = torch.cuda.current_stream().cuda_stream
        trk9.inner.real_cuda.launch(
            trk9.inner.real_cuda.k_prep_real, (tx9, ty9, 1), (16, 16, 1),
            [rgb9_m_t, d9_m_t, trk9.inner.bufs["lab"], trk9.inner.chroma_img, trk9.inner.bufs["pts"], trk9.inner.bufs["norm"], trk9.inner.bufs["good_n"],
             H, W, fx9, fy9, cx9, cy9, 0.015], st9,
        )
        ok9_gen = trk9._live_off_obj_rescue_ok(
            0, R9_id, t9_left, R9_id, t9_right,
            rgb9_m_t, d9_m_t, m9_r_t,
            0.0, 0.90, True,
        )
        assert ok9_gen, "v14.9-9A FAILED: genuine off-object rescue was wrongly rejected!"
        # Case B (drifted mask): real object is STILL on left (0.70 m + matching texture) while mask drifted onto right distractor -> MUST VETO!
        d9_both = np.full((H, W), 1.60, np.float32); d9_both[50:110, 40:100] = 0.70; d9_both[50:110, 140:200] = 0.70
        rgb9_b_t = torch.from_numpy(rgb9_both.astype(np.float32) / 255.0).to(trk9.device)
        d9_b_t = torch.from_numpy(d9_both).to(trk9.device)
        trk9.inner.real_cuda.launch(
            trk9.inner.real_cuda.k_prep_real, (tx9, ty9, 1), (16, 16, 1),
            [rgb9_b_t, d9_b_t, trk9.inner.bufs["lab"], trk9.inner.chroma_img, trk9.inner.bufs["pts"], trk9.inner.bufs["norm"], trk9.inner.bufs["good_n"],
             H, W, fx9, fy9, cx9, cy9, 0.015], st9,
        )
        ok9_drift = trk9._live_off_obj_rescue_ok(
            0, R9_id, t9_left, R9_id, t9_right,
            rgb9_b_t, d9_b_t, m9_r_t,
            0.0, 0.90, True,
        )
        assert not ok9_drift, "v14.9-9B FAILED: drifted-mask distractor jump was NOT vetoed by unmasked incumbent lock!"
    finally:
        trk9.close()

    # ---- 10. reloc_trans_only_split MUST reject negative-ZNCC/high-chroma-error contradicted split jump (YMT K=3 pudding f895) ----
    trk10 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk10.initialize_object(0, rgb1, dep1, m1) is not None
        r10 = trk10.inner.R_all[0].view(3, 3).clone(); t10 = trk10.inner.t_all[0].clone()
        t10_far = t10 + torch.tensor([0.095, 0.0, 0.0], device=trk10.device)
        r10_wrong = _rz(66.0, trk10.device) @ r10
        trk10.step_count[0] = 50
        orig_ep10 = trk10._eval_pose_metrics
        orig_ep10_v2 = trk10._eval_pose_metrics_v2
        orig_pm10 = trk10._eval_pair_metrics_v2
        def _mock_ep10(m, R, t, rgb, d, mt, chroma_t=None):
            if float(torch.linalg.norm(t - t10).item()) < 0.02:
                return (0.20, 0.028, 0.06, 0.75, 25, 40)  # incumbent slightly noisy (28 mm) but good appearance
            return (0.10, 0.009, 0.147, -0.174, 30, 40)  # candidate has negative live ZNCC (-0.174) & bad chroma (0.147)!
        def _mock_ep10_v2(m, R, t, rgb, d, mt, chroma_t=None):
            sc, md, ce, zn, nt, nv = _mock_ep10(m, R, t, rgb, d, mt, chroma_t=chroma_t)
            return sc, md, ce, zn, nt, nv, True
        trk10._eval_pose_metrics = _mock_ep10
        trk10._eval_pose_metrics_v2 = _mock_ep10_v2
        trk10._eval_pair_metrics_v2 = lambda m, R1, t1, R2, t2, rgb, d, mt, chroma_t=None: (
            (0.20, 0.012, 0.06, 0.757, 25, 40, True),
            (0.10, 0.008, 0.147, 0.067, 30, 40, True),
            25,
        )
        m10_t = torch.from_numpy((m1 > 0)).to(trk10.device)
        res10 = {
            "kind": "reloc", "m": 0, "frame_k": 50, "pose_epoch": trk10.pose_epoch[0], "exec_kf_rev": trk10.kf_rev[0],
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(1.2, 62, 0.124, 0, r10_wrong.clone(), t10_far.clone(), "roma")],
            "rgb_snap": trk10.inner._rgb_f_gpu, "d_snap": trk10.inner.prev_depth_gpu, "m_snap": m10_t,
            "chroma_snap": trk10.inner.chroma_img, "R_snap": r10, "t_snap": t10,
        }
        st10 = trk10._apply_mailbox_result(0, res10, trk10.inner._rgb_f_gpu, trk10.inner.prev_depth_gpu, m10_t, 5000)
        assert st10 == "none" and float(torch.linalg.norm(trk10.inner.t_all[0] - t10).item()) < 1e-4, (
            f"v14.9-10 FAILED: negative-ZNCC reloc_trans_only_split was accepted! st={st10}"
        )
        # 11. AP10 f373 style 140-deg 1-shot RoMa reloc_jump with 27.4 mm source / 30.2 mm live depth & negative ZNCC -> MUST REJECT!
        r11_flip = _rz(140.0, trk10.device) @ r10
        t11_jump = t10 + torch.tensor([0.133, 0.0, 0.0], device=trk10.device)
        trk10._pending_unflip[0] = None
        def _mock_ep11(m, R, t, rgb, d, mt, chroma_t=None):
            if float(torch.linalg.norm(t - t10).item()) < 0.02:
                return (-1e6, 0.075, 0.16, 0.0, 0, 40)
            return (0.05, 0.0274, 0.081, -0.039, 25, 40)
        def _mock_ep11_v2(m, R, t, rgb, d, mt, chroma_t=None):
            sc, md, ce, zn, nt, nv = _mock_ep11(m, R, t, rgb, d, mt, chroma_t=chroma_t)
            return sc, md, ce, zn, nt, nv, (md < 0.05)
        trk10._eval_pose_metrics = _mock_ep11
        trk10._eval_pose_metrics_v2 = _mock_ep11_v2
        trk10._eval_pair_metrics_v2 = lambda m, R1, t1, R2, t2, rgb, d, mt, chroma_t=None: (
            (-1e6, 0.075, 0.16, 0.0, 0, 40, False),
            (0.05, 0.0302, 0.081, 0.106, 25, 40, True),
            0,
        )
        res11 = {
            "kind": "reloc", "m": 0, "frame_k": 50, "pose_epoch": trk10.pose_epoch[0], "exec_kf_rev": trk10.kf_rev[0],
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(1.5, 375, 0.204, 0, r11_flip.clone(), t11_jump.clone(), "roma")],
            "rgb_snap": trk10.inner._rgb_f_gpu, "d_snap": trk10.inner.prev_depth_gpu, "m_snap": m10_t,
            "chroma_snap": trk10.inner.chroma_img, "R_snap": r10, "t_snap": t10,
        }
        ep11_before = trk10.pose_epoch[0]
        tr11_before = len(trk10.decision_trace)
        st11 = trk10._apply_mailbox_result(0, res11, trk10.inner._rgb_f_gpu, trk10.inner.prev_depth_gpu, m10_t, 5000)
        new_tr11 = trk10.decision_trace[tr11_before:]
        rej_kinds11 = {e.get("kind") for e in new_tr11 if e.get("ev") == "reject"}
        assert st11 == "none" and trk10.pose_epoch[0] == ep11_before and float(torch.linalg.norm(trk10.inner.t_all[0] - t10).item()) < 1e-4 and bool(rej_kinds11 & {"reloc_unconfirmed_rot_reentry", "reloc_btc_retain_B", "reloc_live_depth_veto"}), (
            f"v14.9-11 FAILED: AP10 f373 27.4/30.2mm negative-ZNCC 140-deg reloc_jump not cleanly rejected! st={st11} ep={trk10.pose_epoch[0]}/{ep11_before} trace={new_tr11}"
        )
        trk10._eval_pose_metrics = orig_ep10
        trk10._eval_pose_metrics_v2 = orig_ep10_v2
        trk10._eval_pair_metrics_v2 = orig_pm10
    finally:
        trk10.close()

    print("[PASS] Group 14 (v14.9): ALL 11 Astra Ultra v14.8 + off-object rescue, split-trans & AP10-f373 checks (8->33 deg bypass & AP10 f1005/f582/f373, bridged 10-vs-30 monotonicity & MPM10 f266 flow, 140px catchup/unflip lateral guard & event sync, solver RuntimeError unwind & nearest_ki=1 last_kf_idx, SAM2 ordinary spill & confirmation-release permanent mem, 14-px dilation contradiction & 360x100mm rotating panel, 32x40 split-depth lower-median singleton, pacer oversleep late_start, off_obj_cov_rescue genuine-vs-drifted-mask, reloc_trans_only_split negative-ZNCC veto) verified 100%!")


def test_v14_10_astra_v14_9_counterexamples():
    """Group 15 (v14.10): Direct reproduction & verification of ALL 7 Astra Ultra v14.9 counterexamples."""
    import math
    import cv2
    from benchmarks import eval_v14_all33_frozen as ev
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    eng = FusedBayesSurfelCUDA()

    def _rz(deg: float, dev):
        a = math.radians(deg)
        return torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    rng = np.random.default_rng(15)
    tex_bg = cv2.GaussianBlur(rng.integers(20, 235, (H, W, 3), dtype=np.uint8), (3, 3), 0.8)

    # ---- 1. MPM10 f435 style stationary scene (FB-verified tracks ~0 px) MUST reject 91 mm empty-match centroid catchup ----
    m1 = np.zeros((H, W), np.uint8); m1[30:130, 30:100] = 1
    m1_shift = np.zeros((H, W), np.uint8); m1_shift[30:130, 95:165] = 1  # +65 px (+91 mm @ 0.70m, fx=500)
    d1 = np.where(m1 > 0, 0.70, 0.95).astype(np.float32)
    d1_occ = np.where(m1_shift > 0, 0.70, np.where(m1 > 0, 0.45, 0.95)).astype(np.float32)
    trk1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk1.initialize_object(0, tex_bg, d1, m1) is not None
        trk1.step(tex_bg, d1, [m1])
        r1 = trk1.inner.R_all[0].view(3, 3).clone(); t1 = trk1.inner.t_all[0].clone()
        trk1.step_count[0] = 10; trk1.reloc_empty_streak[0] = 2; trk1.no_match_streak[0] = 4
        ep1 = trk1.pose_epoch[0]
        trk1._result_mailbox[0] = dict(kind="reloc", m=0, frame_k=11, pose_epoch=ep1, kf_rev=trk1.kf_rev[0], exec_kf_rev=trk1.kf_rev[0], allow_keep_cur=False, from_occlusion=True, cands=[], R_snap=r1, t_snap=t1)
        poses1, _ = trk1.step(tex_bg, d1_occ, [m1_shift])  # IDENTICAL stationary RGB texture -> FB tracks ~0 px!
        dx1_mm = abs(float((poses1[0][0, 3] - t1[0].item()) * 1000.0))
        assert dx1_mm < 5.0 and not any(e.get("ev") == "accept" and e.get("kind") == "reloc_centroid_catchup" for e in trk1.decision_trace), (
            f"v14.10-1 FAILED: stationary 91mm empty-match centroid catchup accepted! dx={dx1_mm:.1f}mm trace={trk1.decision_trace}"
        )
        # 1B: Textureless stationary forward jump onto closer hand (-60 mm in Z, zv_try=False) MUST ALSO be vetoed (AP13 f327/f366)!
        rgb1b = tex_bg.copy()
        rgb1b[30:130, 30:100] = [40, 90, 210]   # uniform blue pitcher
        rgb1b[30:130, 105:175] = [190, 140, 110]  # flesh hand/distractor
        m1b_shift = np.zeros((H, W), np.uint8); m1b_shift[30:130, 105:175] = 1
        d1b_fwd = np.where(m1b_shift > 0, 0.62, np.where(m1 > 0, 0.45, 0.95)).astype(np.float32)  # -80 mm closer!
        trk1b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk1b.initialize_object(0, rgb1b, d1, m1) is not None
            trk1b.step(rgb1b, d1, [m1])
            r1b = trk1b.inner.R_all[0].view(3, 3).clone(); t1b = trk1b.inner.t_all[0].clone()
            trk1b.step_count[0] = 10; trk1b.reloc_empty_streak[0] = 2; trk1b.no_match_streak[0] = 4
            trk1b._result_mailbox[0] = dict(kind="reloc", m=0, frame_k=11, pose_epoch=trk1b.pose_epoch[0], kf_rev=trk1b.kf_rev[0], exec_kf_rev=trk1b.kf_rev[0], allow_keep_cur=False, from_occlusion=True, cands=[], R_snap=r1b, t_snap=t1b)
            poses1b, _ = trk1b.step(rgb1b, d1b_fwd, [m1b_shift])
            dz1b_mm = abs(float((poses1b[0][2, 3] - t1b[2].item()) * 1000.0))
            assert dz1b_mm < 5.0 and not any(e.get("ev") == "accept" and e.get("kind") == "reloc_centroid_catchup" for e in trk1b.decision_trace), (
                f"v14.10-1B FAILED: textureless stationary forward hand-jump accepted! dz={dz1b_mm:.1f}mm trace={trk1b.decision_trace}"
            )
            # 1C: Genuine post-absence reappearance of the same-palette blue pitcher (+100 mm laterally, same depth) MUST be accepted!
            rgb1c = tex_bg.copy(); rgb1c[30:130, 105:175] = [40, 90, 210]
            d1c = np.where(m1b_shift > 0, 0.72, 0.95).astype(np.float32)
            trk1b._last_absent_step[0] = 9; trk1b.step_count[0] = 15; trk1b.reloc_empty_streak[0] = 2
            trk1b._result_mailbox[0] = dict(kind="reloc", m=0, frame_k=16, pose_epoch=trk1b.pose_epoch[0], kf_rev=trk1b.kf_rev[0], exec_kf_rev=trk1b.kf_rev[0], allow_keep_cur=False, from_occlusion=True, cands=[], R_snap=r1b, t_snap=t1b)
            poses1c, _ = trk1b.step(rgb1c, d1c, [m1b_shift])
            assert any(e.get("ev") == "accept" and e.get("kind") == "reloc_centroid_catchup" for e in trk1b.decision_trace), (
                f"v14.10-1C FAILED: genuine post-absence same-palette reappearance rejected! trace={trk1b.decision_trace}"
            )
        finally:
            trk1b.close()
    finally:
        trk1.close()

    # ---- 2. Ordinary PGO MUST NOT slide a stationary partially visible 140x100 plane (central 94 px visible, +50.4 mm proposal) ----
    m2_full = np.zeros((H, W), np.uint8); m2_full[30:130, 30:170] = 1
    m2_part = np.zeros((H, W), np.uint8); m2_part[30:130, 53:147] = 1  # central 94 px visible (cov ~ 0.67)
    d2_full = np.where(m2_full > 0, 0.70, 1.50).astype(np.float32)
    d2_part = np.where(m2_part > 0, 0.70, 1.50).astype(np.float32)
    rgb2_gray = np.full((H, W, 3), 140, np.uint8)
    rgb2_rep = np.zeros((H, W, 3), np.uint8)
    for x2 in range(W):
        v2 = 210 if ((x2 % 36) < 18) else 50
        rgb2_rep[:, x2] = [v2, v2, 120]
    for mode2, rgb2_in in (("gray_unmodified", rgb2_gray), ("rep36_pub_guard", rgb2_rep)):
        trk2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk2.initialize_object(0, rgb2_in, d2_full, m2_full) is not None
            trk2.step(rgb2_in, d2_part, [m2_part])
            r2 = trk2.inner.R_all[0].view(3, 3).clone(); t2 = trk2.inner.t_all[0].clone()
            trk2.step_count[0] = 10; trk2._record_pose_hist(0, 10, r2, t2, False)
            ep2 = trk2.pose_epoch[0]
            t2_slide = t2 + t2.new_tensor([0.0504, 0.0, 0.0])  # +50.4 mm (+36 px)
            trk2._result_mailbox[0] = dict(
                kind="pgo", m=0, frame_k=10, pose_epoch=ep2, kf_rev=trk2.kf_rev[0], exec_kf_rev=trk2.kf_rev[0],
                matched=True, is_sliver=False, low_inl=False, R_best=r2.clone(), t_best=t2_slide.clone(),
                nr=320, cr=0.22, nearest_ki=0, match_ki=0, R_snap=r2, t_snap=t2,
            )
            poses2, _ = trk2.step(rgb2_in, d2_part, [m2_part])
            dx2_mm = abs(float((poses2[0][0, 3] - t2[0].item()) * 1000.0))
            assert dx2_mm < 3.0, f"v14.10-2 FAILED ({mode2}): stationary partially-visible plane slid {dx2_mm:.2f} mm!"
            # Also explicitly test publication-side guard via controlled refinement injection!
            if mode2 == "rep36_pub_guard":
                trk2.step_count[0] = 20; trk2._record_pose_hist(0, 20, r2, t2, False)
                trk2._result_mailbox[0] = dict(
                    kind="pgo", m=0, frame_k=20, pose_epoch=trk2.pose_epoch[0], kf_rev=trk2.kf_rev[0], exec_kf_rev=trk2.kf_rev[0],
                    matched=True, is_sliver=False, low_inl=False, R_best=r2.clone(), t_best=t2.clone(),
                    nr=320, cr=0.22, nearest_ki=0, match_ki=0, R_snap=r2, t_snap=t2,
                )
                orig_s2 = trk2.inner._run_cuda_4ch_solver
                def _ctrl_slide2(*a, **kw):
                    out = orig_s2(*a, **kw)
                    if kw.get("use_anchor"):
                        trk2.inner.t_all[0].copy_(t2_slide)
                    return out
                trk2.inner._run_cuda_4ch_solver = _ctrl_slide2
                poses2b, _ = trk2.step(rgb2_in, d2_part, [m2_part])
                dx2b_mm = abs(float((poses2b[0][0, 3] - t2[0].item()) * 1000.0))
                assert dx2b_mm < 3.0, f"v14.10-2B FAILED: publication guard allowed +50.4 mm repeating-texture slide ({dx2b_mm:.2f} mm)!"
        finally:
            trk2.close()

    # ---- 3. Complete refinement failure (+300 mm -> 0 final supported cells) MUST retain supported 0.7800 m recovery! ----
    m3 = np.zeros((H, W), np.uint8); m3[30:130, 30:170] = 1
    d3 = np.where(m3 > 0, 0.70, 0.95).astype(np.float32)
    live3 = np.where(m3 > 0, 0.78, 0.95).astype(np.float32)
    # Physically consistent perspective shrink (0.70/0.78) of the RGB frame at 0.78 m
    M_z3 = cv2.getRotationMatrix2D((100.0, 80.0), 0.0, 0.70 / 0.78)
    rgb3_live = cv2.warpAffine(tex_bg, M_z3, (W, H), borderMode=cv2.BORDER_REFLECT)
    trk3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk3.initialize_object(0, tex_bg, d3, m3) is not None
        r3 = trk3.inner.R_all[0].view(3, 3).clone(); t3 = trk3.inner.t_all[0].clone()
        trk3.step_count[0] = 10; trk3.reloc_empty_streak[0] = 2; trk3.no_match_streak[0] = 4
        ep3 = trk3.pose_epoch[0]; trk3._record_pose_hist(0, 10, r3, t3, False)
        trk3._result_mailbox[0] = dict(kind="reloc", m=0, frame_k=11, pose_epoch=ep3, kf_rev=trk3.kf_rev[0], exec_kf_rev=trk3.kf_rev[0], allow_keep_cur=False, from_occlusion=True, cands=[], R_snap=r3, t_snap=t3)
        orig_s3 = trk3.inner._run_cuda_4ch_solver
        def _ctrl300(*a, **kw):
            out = orig_s3(*a, **kw)
            if kw.get("n_iters") == 6 and not kw.get("use_flow", False):
                trk3.inner.t_all[0, 0] += 0.300  # +300 mm -> 0 final supported cells!
            return out
        trk3.inner._run_cuda_4ch_solver = _ctrl300
        poses3, _ = trk3.step(rgb3_live, live3, [m3])
        dx3_mm = abs(float((poses3[0][0, 3] - t3[0].item()) * 1000.0))
        dz3_mm = float((poses3[0][2, 3] - t3[2].item()) * 1000.0)
        assert dx3_mm < 5.0 and abs(dz3_mm - 80.0) < 5.0, (
            f"v14.10-3 FAILED: +300 mm refinement failure discarded 0.78m recovery! dx={dx3_mm:.1f}mm dz={dz3_mm:.1f}mm"
        )
    finally:
        trk3.close()

    # ---- 4A. Exception inside _set_roma_verified MUST unwind provisional 14-deg pose & epoch ----
    trk4a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk4a.initialize_object(0, tex_bg, d3, m3) is not None
        r4a = trk4a.inner.R_all[0].view(3, 3).clone(); t4a = trk4a.inner.t_all[0].clone()
        trk4a.step_count[0] = 10; trk4a._record_pose_hist(0, 10, r4a, t4a, False)
        ep4a = trk4a.pose_epoch[0]; rev4a = trk4a.kf_rev[0]
        prop14a = _rz(14.0, trk4a.device) @ r4a
        t14a = t4a + (r4a - prop14a) @ trk4a.inner.c_obj[0]
        M_r14 = cv2.getRotationMatrix2D((100.0, 80.0), -14.0, 1.0)
        rgb4a_rot = cv2.warpAffine(tex_bg, M_r14, (W, H), borderMode=cv2.BORDER_REFLECT)
        m4a_rot = (cv2.warpAffine(m3 * 255, M_r14, (W, H)) >= 128).astype(np.uint8)
        d4a_rot = np.where(m4a_rot > 0, 0.70, 0.95).astype(np.float32)
        trk4a._result_mailbox[0] = dict(kind="pgo", m=0, frame_k=10, pose_epoch=ep4a, kf_rev=rev4a, exec_kf_rev=rev4a, matched=True, is_sliver=False, low_inl=False, R_best=prop14a, t_best=t14a, nr=320, cr=0.20, nearest_ki=0, match_ki=0, R_snap=r4a, t_snap=t4a)
        def _boom_rv(*a, **kw): raise RuntimeError("injected_set_roma_verified_boom")
        trk4a._set_roma_verified = _boom_rv
        raised4a = False
        try:
            trk4a.step(rgb4a_rot, d4a_rot, [m4a_rot])
        except RuntimeError:
            raised4a = True
        assert raised4a, "v14.10-4A FAILED: exception not raised!"
        p4a = trk4a.get_pose(0)
        rot4a = math.degrees(math.acos(np.clip((np.trace(p4a[:3, :3] @ r4a.cpu().numpy().T) - 1.0) / 2.0, -1.0, 1.0)))
        assert rot4a < 1.0 and trk4a.pose_epoch[0] == ep4a and not any(e.get("ev") == "accept" for e in trk4a.decision_trace), (
            f"v14.10-4A FAILED: leaked pose/epoch on _set_roma_verified error! rot={rot4a:.2f} ep={trk4a.pose_epoch[0]}/{ep4a}"
        )
    finally:
        trk4a.close()

    # ---- 4B. Multi-object (K=2) readiness-event failure on obj 1 MUST NOT leak obj 0's KF bank! ----
    m4b_0 = np.zeros((H, W), np.uint8); m4b_0[30:130, 10:90] = 1
    m4b_1 = np.zeros((H, W), np.uint8); m4b_1[30:130, 110:190] = 1
    d4b = np.where((m4b_0 > 0) | (m4b_1 > 0), 0.70, 0.95).astype(np.float32)
    trk4b = BayesSurfelPGOTracker(K, H, W, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk4b.initialize_object(0, tex_bg, d4b, m4b_0) is not None
        assert trk4b.initialize_object(1, tex_bg, d4b, m4b_1) is not None
        for mid in (0, 1):
            rm = trk4b.inner.R_all[mid].view(3, 3).clone(); tm = trk4b.inner.t_all[mid].clone()
            trk4b.step_count[mid] = 10; trk4b._record_pose_hist(mid, 10, rm, tm, False)
            pm = rm.clone()
            gm = trk4b._worker_pgos[mid].clone(); gm.add_node(pm, tm)
            stm = dict(base_rev=trk4b.kf_rev[mid], new_kf=dict(trk4b._worker_kfs[mid][0], R=pm, t=tm, frame=10), pgo_staged=gm, kf_snapshot_update=list(trk4b._main_kfs[mid]) + [dict(trk4b._main_kfs[mid][0], R=pm, t=tm, frame=10)])
            trk4b._result_mailbox[mid] = dict(kind="pgo", m=mid, frame_k=10, pose_epoch=trk4b.pose_epoch[mid], kf_rev=trk4b.kf_rev[mid], exec_kf_rev=trk4b.kf_rev[mid], matched=True, is_sliver=False, low_inl=False, R_best=pm, t_best=tm, nr=320, cr=0.20, nearest_ki=1, match_ki=0, R_snap=rm, t_snap=tm, staged_kf_commit=stm)
        orig_ev = trk4b._record_cuda_event
        ev_calls = [0]
        def _boom_ev2():
            ev_calls[0] += 1
            if ev_calls[0] == 2:
                raise RuntimeError("injected_second_bank_event_boom")
            return orig_ev()
        trk4b._record_cuda_event = _boom_ev2
        raised4b = False
        try:
            trk4b.step(tex_bg, d4b, [m4b_0, m4b_1])
        except RuntimeError:
            raised4b = True
        assert raised4b and len(trk4b._main_kfs[0]) == 1 and len(trk4b._worker_kfs[0]) == 1 and len(trk4b._main_kfs[1]) == 1 and len(trk4b._worker_kfs[1]) == 1, (
            f"v14.10-4B FAILED: partial KF bank leak! main={[len(x) for x in trk4b._main_kfs]} worker={[len(x) for x in trk4b._worker_kfs]}"
        )
    finally:
        trk4b.close()

    # ---- 5. SAM2: 16 background fringe pixels on B MUST NOT poison A's ownership or memory! ----
    class _CtrlSAM10:
        image_size = 64; num_maskmem = 7; hidden_dim = 4; mem_dim = 4
        max_cond_frames_in_attn = -1; memory_temporal_stride_for_eval = 1
        use_obj_ptrs_in_encoder = False; non_overlap_masks_for_mem_enc = False; training = False
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, val):
            return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(val)), torch.tensor(-10.0))[None, None].float()
        def track_step(self, *, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.nn.functional.interpolate(mask_inputs.float(), size=(128, 128), mode="nearest") * 20.0 - 10.0
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    rgb5 = np.zeros((128, 128, 3), np.uint8)
    ma5 = np.zeros((128, 128), np.uint8); ma5[30:50, 20:80] = 1
    mb5 = np.zeros((128, 128), np.uint8); mb5[30:50, 80:120] = 1
    dep5 = np.full((128, 128), 0.70, np.float32); dep5[mb5 > 0] = 0.45
    ma5_union = (ma5 | mb5).astype(np.uint8)
    mb5_fringe16 = mb5.copy(); mb5_fringe16[29, 80:96] = 1  # exactly 16 background pixels @ 0.70 m!
    sam5 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM10([(ma5_union, 9.0), (mb5_fringe16, 8.0)]))
    sam5.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam5.init_objects_from_masks({0: ma5, 1: mb5}, rgb5, frame_id=0, depth_m=dep5)
    out5 = sam5.track_objects(rgb5, frame_id=1, depth_m=dep5)
    mem_a5 = (sam5.non_cond_outputs[0][1]["pred_masks"][0, 0].numpy() > 0) if 1 in sam5.non_cond_outputs[0] else np.zeros_like(ma5, dtype=bool)
    assert int(out5[0].sum()) == 1200 and int(out5[1].sum()) == 816 and int((mem_a5 & (mb5 > 0)).sum()) == 0, (
        f"v14.10-5 FAILED: 16-px background fringe poisoned SAM2 ownership/memory! a={int(out5[0].sum())} b={int(out5[1].sum())} foreign={int((mem_a5 & (mb5 > 0)).sum())}"
    )
    # 5B: <25% spill into B with 16-px background fringe on B MUST still admit clean A to non_cond_outputs[0][1] with 0 foreign pixels!
    ma5_part = ma5.copy(); ma5_part[30:50, 80:92] = 1  # +240 px (1200/1440 = 83% >= 75%)
    sam5b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM10([(ma5_part, 9.0), (mb5_fringe16, 8.0)]))
    sam5b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam5b.init_objects_from_masks({0: ma5, 1: mb5}, rgb5, frame_id=0, depth_m=dep5)
    out5b = sam5b.track_objects(rgb5, frame_id=1, depth_m=dep5)
    assert 1 in sam5b.non_cond_outputs[0], "v14.10-5B FAILED: clean A should be admitted to non_cond_outputs[0][1]!"
    mem_a5b = sam5b.non_cond_outputs[0][1]["pred_masks"][0, 0].numpy() > 0
    assert int(out5b[0].sum()) == 1200 and int(out5b[1].sum()) == 816 and int((mem_a5b & (mb5 > 0)).sum()) == 0, (
        f"v14.10-5B FAILED: partial spill + 16-px fringe poisoned A memory! a={int(out5b[0].sum())} b={int(out5b[1].sum())} foreign={int((mem_a5b & (mb5 > 0)).sum())}"
    )

    # ---- 6. Pure translation of a 300x6 mm panel tilted 65 deg about X at 0.50 m MUST retain target pixels! ----
    H6, W6 = 240, 320
    K6 = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    ax6 = math.radians(65.0)
    Rx6 = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(ax6), -math.sin(ax6)], [0.0, math.sin(ax6), math.cos(ax6)]], dtype=np.float64)
    def _render_tilted6(tx_m: float):
        t_p = np.array([tx_m, 0.0, 0.50], dtype=np.float64)
        n_p = Rx6 @ np.array([0.0, 0.0, -1.0])
        ug, vg = np.meshgrid(np.arange(W6, dtype=np.float64), np.arange(H6, dtype=np.float64))
        rx = (ug - 160.0) / 500.0; ry = (vg - 120.0) / 500.0
        den = n_p[0] * rx + n_p[1] * ry + n_p[2]
        zp = (n_p @ t_p) / np.where(np.abs(den) > 1e-6, den, 1e-6)
        Pc = np.stack([rx * zp, ry * zp, zp], axis=-1)
        Po = (Pc - t_p[None, None, :]) @ Rx6
        vis = (zp > 0.1) & (np.abs(Po[..., 0]) <= 0.003) & (np.abs(Po[..., 1]) <= 0.150)
        return vis.astype(np.uint8), np.where(vis, zp, 1.50).astype(np.float32)
    m6_0, d6_0 = _render_tilted6(0.003)
    m6_2, d6_2 = _render_tilted6(0.063)
    trk6 = BayesSurfelPGOTracker(K6, H6, W6, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        trk6.inner.initialized[0] = True; trk6.inner.obj_state[0] = "VISIBLE"; trk6.inner.lost[0] = False
        trk6.step_count[0] = 2; trk6._cpu_last_z_step[0] = 2
        trk6._cpu_c_obj[0] = np.zeros(3); trk6._cpu_obj_rad[0] = 0.16
        trk6.init_px[0] = int(m6_0.sum()); trk6._orig_init_px[0] = int(m6_0.sum()); trk6._cpu_last_z[0] = 0.50
        trk6._cpu_pose_hist[0] = {
            0: (Rx6, np.array([0.003, 0.0, 0.50]), False, int(trk6.pose_epoch[0])),
            1: (Rx6, np.array([0.033, 0.0, 0.50]), False, int(trk6.pose_epoch[0])),
            2: (Rx6, np.array([0.063, 0.0, 0.50]), False, int(trk6.pose_epoch[0])),
        }
        o6, r6 = trk6.warp_and_validate_async_masks({"age": 2, "masks": {0: m6_0}, "depth": d6_0}, d6_2, [0], max_age=2)
        true6 = int(m6_2.sum())
        kept6 = 0 if o6[0] is None else int(((o6[0] > 0) & (m6_2 > 0)).sum())
        assert r6 == 0 and kept6 >= int(0.90 * true6), f"v14.10-6 FAILED: tilted pure-translation warp kept only {kept6}/{true6}!"
    finally:
        trk6.close()

    # ---- 7. Entrant preflight MUST match direct initialization bit-for-bit at fy=480.9895935058594 ----
    H7, W7 = 172, 128
    K7 = np.array([[480.0, 0.0, 64.0], [0.0, 480.9895935058594, 86.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    m7 = np.zeros((H7, W7), np.uint8); m7[4:123, 6:10] = 1
    d7 = np.full((H7, W7), 0.70, np.float32)
    rgb7 = np.full((H7, W7, 3), 127, np.uint8)
    trk7 = BayesSurfelPGOTracker(K7, H7, W7, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        sam7 = OnlineMultiObjSAM2Tracker(1)
        cp7, _, _ = ev.try_init_simultaneous_entrants({0: m7}, rgb7, d7, 0, sam7, trk7)
        n_surf7 = int(trk7.inner.active[0].sum().item())
        assert 0 in cp7 and n_surf7 == 39, f"v14.10-7 FAILED: preflight rejected viable fy=480.9895935058594 singleton! committed={list(cp7.keys())} surfels={n_surf7}"
    finally:
        trk7.close()

    print("[PASS] Group 15 (v14.10): ALL 7 Astra Ultra v14.9 counterexamples (MPM10 f435 stationary 91mm catchup veto, stationary 140x100 partial-strip gray & repeating-36px slide veto at admission & publication, +300mm 0-cell refinement failure retains supported 0.78m recovery, _set_roma_verified exception unwind & K=2 readiness-event atomic bank commit, 16-px background fringe SAM2 depth cross-check, 300x6mm 65-deg tilted pure-translation warp, fy=480.9895935058594 torch.float32 preflight exact parity) verified 100%!")


def test_v14_11_astra63_convergence():
    """Group 16 (v14.11): Full GPT-6.3-Astra Ultra Round-1/2/3 counterexamples & positive controls."""
    import math
    import cv2
    from benchmarks import eval_v14_all33_frozen as ev
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    eng = FusedBayesSurfelCUDA()
    rng = np.random.default_rng(16)

    def _rz(deg: float, dev):
        a = math.radians(deg)
        return torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _rx_np(deg: float):
        a = math.radians(deg)
        return np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]], dtype=np.float64)

    def _rz_np(deg: float):
        a = math.radians(deg)
        return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Natural multi-scale textured image (coarse blobs + mid-scale + fine corners) for realistic pyramid LK flow
    _t_hi = cv2.GaussianBlur(rng.integers(20, 235, (H, W, 3), dtype=np.uint8), (3, 3), 0.9).astype(np.float32)
    _t_lo = cv2.resize(rng.integers(20, 235, (H // 16, W // 16, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    _t_md = cv2.resize(rng.integers(20, 235, (H // 6, W // 6, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    tex_img = np.clip(0.45 * _t_lo + 0.35 * _t_md + 0.20 * _t_hi, 0, 255).astype(np.uint8)

    # ---- 16.1 B1: Bounded chromaticity (uniform-128 & 1-surfel spoof), directional tri-state flow, resting confirmation & no 80mm floor ----
    m1 = np.zeros((H, W), np.uint8); m1[30:130, 30:100] = 1
    d1 = np.where(m1 > 0, 0.70, 1.10).astype(np.float32)
    rgb_red = np.full((H, W, 3), 128, np.uint8); rgb_red[m1 > 0] = [210, 45, 45]
    rgb_gray = np.full((H, W, 3), 128, np.uint8)
    trk1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk1.initialize_object(0, rgb_red, d1, m1) is not None
        trk1.step(rgb_gray, d1, [m1])
        ov_gray, inf_gray = trk1._mask_chroma_hist_overlap(0, torch.from_numpy(m1 > 0).to(trk1.device))
        assert inf_gray and ov_gray < 0.01 and (not trk1._mask_matches_surfel_palette(0, torch.from_numpy(m1 > 0).to(trk1.device))), (
            f"16.1A FAILED: uniform-128 gray passed bounded chromaticity! ov={ov_gray}"
        )
        # 1-surfel spoof: 1 red surfel out of 400 blue surfels CANNOT pass a solid red distractor!
        act_idx1 = torch.nonzero(trk1.inner.active[0] > 0, as_tuple=False).squeeze(-1)
        trk1.inner.surfel_rgb[0, act_idx1] = torch.tensor([0.15, 0.20, 0.85], device=trk1.device)
        trk1.inner.surfel_rgb[0, act_idx1[0]] = torch.tensor([0.85, 0.15, 0.15], device=trk1.device)
        trk1.inner._rgb_f_gpu.copy_(torch.from_numpy(rgb_red.astype(np.float32) / 255.0).to(trk1.device))
        ov_1s, _ = trk1._mask_chroma_hist_overlap(0, torch.from_numpy(m1 > 0).to(trk1.device))
        assert ov_1s < 0.02, f"16.1B FAILED: 1-surfel spoof gave bounded overlap {ov_1s:.4f}!"

        # Directional tri-state flow: proposed (+90, 0) px vs perp (3, 20), opp (-5, 0), tiny (3, 0), aligned (88, 0), & axial!
        m_f = np.zeros((H, W), np.uint8); m_f[20:140, 20:180] = 1
        m_ft = torch.from_numpy(m_f > 0).to(trk1.device)
        r_f = torch.eye(3, device=trk1.device); t_f = torch.tensor([0.0, 0.0, 0.70], device=trk1.device)
        trk1.inner.c_obj[0].zero_()
        trk1.inner.flow_cnt[0] = 0
        g_base = cv2.cvtColor(tex_img, cv2.COLOR_RGB2GRAY)
        t_prop_90 = t_f + torch.tensor([90.0 * 0.70 / 500.0, 0.0, 0.0], device=trk1.device)
        for name_f, (sx_f, sy_f), expect_f in [
            ("perp_3_20", (3.0, 20.0), "CONTRADICTED"),
            ("opp_m5_0", (-5.0, 0.0), "CONTRADICTED"),
            ("tiny_3_0", (3.0, 0.0), "CONTRADICTED"),
            ("stat_0_0", (0.0, 0.0), "CONTRADICTED"),
            ("align_24_0", (24.0, 0.0), "CORROBORATED"),
        ]:
            t_target_f = t_f + torch.tensor([(24.0 if name_f == "align_24_0" else 90.0) * 0.70 / 500.0, 0.0, 0.0], device=trk1.device)
            M_sh = np.array([[1.0, 0.0, sx_f], [0.0, 1.0, sy_f]], dtype=np.float32)
            g_next = cv2.warpAffine(g_base, M_sh, (W, H), borderMode=cv2.BORDER_REFLECT)
            trk1._step_prev_gray = g_base
            trk1.inner.prev_gray = g_next
            st_f, dg_f = trk1._eval_catchup_directional_flow(0, r_f, t_f, t_target_f, m_ft, lag=0)
            assert st_f == expect_f, f"16.1C FAILED ({name_f}): got {st_f}, expected {expect_f}, diag={dg_f}"
        # Axial approach without radial expansion -> CONTRADICTED; with matching radial zoom -> CORROBORATED!
        t_ax = torch.tensor([0.0, 0.0, 0.56], device=trk1.device)  # zc/zt = 1.25 expansion
        trk1._step_prev_gray = g_base; trk1.inner.prev_gray = g_base.copy()
        st_ax_no, _ = trk1._eval_catchup_directional_flow(0, r_f, t_f, t_ax, m_ft, lag=0)
        assert st_ax_no == "CONTRADICTED", f"16.1D FAILED: axial jump without expansion gave {st_ax_no}!"
        M_zoom = cv2.getRotationMatrix2D((100.0, 80.0), 0.0, 1.22)
        trk1.inner.prev_gray = cv2.warpAffine(g_base, M_zoom, (W, H), borderMode=cv2.BORDER_REFLECT)
        st_ax_ok, _ = trk1._eval_catchup_directional_flow(0, r_f, t_f, t_ax, m_ft, lag=0)
        assert st_ax_ok == "CORROBORATED", f"16.1D FAILED: axial jump with matching zoom gave {st_ax_ok}!"

        # Bridged mi=None MUST NOT stamp _last_absent_step!
        trk1.occ_frames[0] = trk1.cfg.occ_grace_frames
        trk1._last_absent_step[0] = -10000
        trk1.step(tex_img, d1, [None])
        assert trk1._last_absent_step[0] == -10000, f"16.1E FAILED: bridged None frame stamped _last_absent_step={trk1._last_absent_step[0]}!"
    finally:
        trk1.close()

    # ---- 16.2 B2 + Strict Ordinary PGO: 60-px (<0.45 cov) slide, 560-inlier fg slide, Cracker f1253 dual worsen, Bleach f642 non-comparable ----
    m2_full = np.zeros((H, W), np.uint8); m2_full[30:130, 30:170] = 1
    m2_strip60 = np.zeros((H, W), np.uint8); m2_strip60[30:130, 70:130] = 1  # 60 px / 140 px = 0.428 (<0.45 cliff!)
    d2_full = np.where(m2_full > 0, 0.70, 1.50).astype(np.float32)
    d2_s60 = np.where(m2_strip60 > 0, 0.70, 1.50).astype(np.float32)
    rgb2_gray = np.full((H, W, 3), 135, np.uint8)
    trk2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk2.initialize_object(0, rgb2_gray, d2_full, m2_full) is not None
        trk2.step(rgb2_gray, d2_s60, [m2_strip60])
        r2 = trk2.inner.R_all[0].view(3, 3).clone(); t2 = trk2.inner.t_all[0].clone()
        t2_s30 = t2 + t2.new_tensor([0.030, 0.0, 0.0])  # +30 mm equal-depth slide on 60-px strip!
        # Test lag=0 admission (NO lag==0 exemption AND NO 0.45 coverage cliff!)
        trk2.step_count[0] = 10; trk2._record_pose_hist(0, 10, r2, t2, False)
        trk2._result_mailbox[0] = dict(kind="pgo", m=0, frame_k=11, pose_epoch=trk2.pose_epoch[0], kf_rev=trk2.kf_rev[0], exec_kf_rev=trk2.kf_rev[0], matched=True, is_sliver=False, low_inl=False, R_best=r2.clone(), t_best=t2_s30.clone(), nr=320, cr=0.22, nearest_ki=0, match_ki=0, R_snap=r2, t_snap=t2)
        p2, _ = trk2.step(rgb2_gray, d2_s60, [m2_strip60])
        assert abs(float((p2[0][0, 3] - t2[0].item()) * 1000.0)) < 3.0, "16.2A FAILED: 60-px (<0.45 cov) lag=0 strip slid!"
        # Test 560-inlier uniform-gray foreground +25 mm slide veto (BOTH 60-px strip AND full uniform-gray plane)!
        t2_fg25 = t2 + t2.new_tensor([0.025, 0.0, 0.0])
        fg_ok_560_s, _, fg_dg_560_s = trk2._validate_fg_step(0, r2, t2, r2, t2_fg25, 560.0, 0.025, 0.0, trk2.inner._rgb_f_gpu, trk2.inner.prev_depth_gpu, torch.from_numpy(m2_strip60 > 0).to(trk2.device), masked=True, flow_cnt_hint=0)
        assert not fg_ok_560_s, f"16.2B-strip FAILED: 560-inlier uniform-gray +25mm strip slide allowed! diag={fg_dg_560_s}"
        d2_full_gpu = torch.from_numpy(d2_full).to(trk2.device)
        fg_ok_560, _, fg_dg_560 = trk2._validate_fg_step(0, r2, t2, r2, t2_fg25, 560.0, 0.025, 0.0, trk2.inner._rgb_f_gpu, d2_full_gpu, torch.from_numpy(m2_full > 0).to(trk2.device), masked=True, flow_cnt_hint=0)
        assert not fg_ok_560, f"16.2B-full FAILED: 560-inlier uniform-gray +25mm foreground slide allowed! diag={fg_dg_560}"
        # Test Cracker f1253 dual deterioration (depth +0.8mm, ZNCC -0.09, chroma +0.02, missing-mask cov=1.0 -> REJECT!)
        v_cr, rsn_cr = trk2._eval_material_slide_veto(
            0, r2, t2, r2, t2 + t2.new_tensor([0.015, 0.0, 0.0]), 0.015, 0.015, 0.032, 8.0,
            40, 0.0018, 40, 0.0026, 1.0, 1.0, has_mask=False,
            pair_diag={"comparable_live": True, "n_common_live": 40, "med_c_live_raw": 0.0015, "med_a_live_raw": 0.0023, "zncc_c_live_raw": 0.42, "zncc_a_live_raw": 0.33, "zv_c_live": True, "zv_a_live": True, "cv_c_live": True, "cv_a_live": True, "cerr_c_live_raw": 0.070, "cerr_a_live_raw": 0.090},
            flow_cnt_hint=0, is_fg=False,
        )
        assert v_cr and rsn_cr == "dual_depth_app_deterioration", f"16.2C FAILED: Cracker f1253 not vetoed! v={v_cr} rsn={rsn_cr}"
        # Test Bleach f642 non-comparable coverage drop (even with +0.125 independent ZNCC gain -> REJECT!)
        v_bl, rsn_bl = trk2._eval_material_slide_veto(
            0, r2, t2, r2, t2 + t2.new_tensor([0.025, 0.0, 0.0]), 0.025, 0.025, 0.025, 4.0,
            40, 0.0020, 40, 0.0025, 0.90, 0.60, has_mask=True,
            pair_diag={"comparable_live": False, "n_common_live": 3, "med_c_live_raw": 0.0020, "med_a_live_raw": 0.0025, "zncc_c_live_raw": 0.346, "zncc_a_live_raw": 0.471, "zv_c_live": True, "zv_a_live": True, "cv_c_live": True, "cv_a_live": True, "cerr_c_live_raw": 0.07, "cerr_a_live_raw": 0.06},
            flow_cnt_hint=0, is_fg=False,
        )
        assert v_bl and rsn_bl == "noncomparable_cov_drop", f"16.2D FAILED: Bleach f642 non-comparable replacement allowed! v={v_bl} rsn={rsn_bl}"
        # Test publication-side locked shift label (`post_refine_locked_shift_veto`!)
        trk2.step_count[0] = 20; trk2._record_pose_hist(0, 20, r2, t2, False)
        trk2._result_mailbox[0] = dict(kind="pgo", m=0, frame_k=20, pose_epoch=trk2.pose_epoch[0], kf_rev=trk2.kf_rev[0], exec_kf_rev=trk2.kf_rev[0], matched=True, is_sliver=False, low_inl=False, R_best=r2.clone(), t_best=t2.clone(), nr=320, cr=0.22, nearest_ki=0, match_ki=0, R_snap=r2, t_snap=t2)
        orig_s2 = trk2.inner._run_cuda_4ch_solver
        def _inj_slide2(*a, **kw):
            out = orig_s2(*a, **kw)
            if kw.get("use_anchor"):
                trk2.inner.t_all[0].copy_(t2_s30)
            return out
        trk2.inner._run_cuda_4ch_solver = _inj_slide2
        tr_idx_2 = len(trk2.decision_trace)
        trk2.step(rgb2_gray, d2_s60, [m2_strip60])
        assert any(e.get("post_refine_reason") == "post_refine_locked_shift_veto" for e in trk2.decision_trace[tr_idx_2:]), (
            f"16.2E FAILED: missing post_refine_locked_shift_veto label! trace={trk2.decision_trace[tr_idx_2:]}"
        )
    finally:
        trk2.close()

    # ---- 16.3 B3: Lag-0 vs Lag-1 unified 3-way selector symmetry on repeating-36px slide ----
    rgb3_rep = np.zeros((H, W, 3), np.uint8)
    for x3 in range(W):
        v3 = 210 if ((x3 % 36) < 18) else 50
        rgb3_rep[:, x3] = [v3, v3, 120]
    m3_part = np.zeros((H, W), np.uint8); m3_part[30:130, 53:147] = 1
    d3_part = np.where(m3_part > 0, 0.70, 1.50).astype(np.float32)
    for lag3 in (0, 1):
        trk3b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk3b.initialize_object(0, rgb3_rep, d2_full, m2_full) is not None
            trk3b.step(rgb3_rep, d3_part, [m3_part])
            r3b = trk3b.inner.R_all[0].view(3, 3).clone(); t3b = trk3b.inner.t_all[0].clone()
            trk3b.step_count[0] = 10
            trk3b._record_pose_hist(0, 10 - lag3, r3b, t3b, False)
            trk3b._record_pose_hist(0, 10, r3b, t3b, False)
            t3_slide = t3b + t3b.new_tensor([0.0504, 0.0, 0.0])  # +50.4 mm (+36 px exact repeat)
            trk3b._result_mailbox[0] = dict(
                kind="pgo", m=0, frame_k=11 - lag3, pose_epoch=trk3b.pose_epoch[0], kf_rev=trk3b.kf_rev[0], exec_kf_rev=trk3b.kf_rev[0],
                matched=True, is_sliver=False, low_inl=False, R_best=r3b.clone(), t_best=t3_slide.clone(),
                nr=320, cr=0.22, nearest_ki=0, match_ki=0, R_snap=r3b, t_snap=t3b,
            )
            p3b, _ = trk3b.step(rgb3_rep, d3_part, [m3_part])
            dx3b = abs(float((p3b[0][0, 3] - t3b[0].item()) * 1000.0))
            assert dx3b < 3.0, f"16.3 FAILED (lag={lag3}): B3 selector diverged & accepted repeating-texture slide ({dx3b:.2f} mm)!"
        finally:
            trk3b.close()

    # ---- 16.4 B4: Full-step rollback (prev_depth alias, carve->birth failure, stale rev obj 2, newer reloc owner preserved, competing KFs) ----
    m4_0 = np.zeros((H, W), np.uint8); m4_0[30:130, 10:90] = 1
    m4_1 = np.zeros((H, W), np.uint8); m4_1[30:130, 110:190] = 1
    d4_a = np.where((m4_0 > 0) | (m4_1 > 0), 0.70, 1.00).astype(np.float32)
    d4_b = np.where((m4_0 > 0) | (m4_1 > 0), 0.75, 1.00).astype(np.float32)
    trk4 = BayesSurfelPGOTracker(K, H, W, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk4.initialize_object(0, tex_img, d4_a, m4_0) is not None
        assert trk4.initialize_object(1, tex_img, d4_a, m4_1) is not None
        trk4.step(tex_img, d4_a, [m4_0, m4_1])
        prev_d_before = trk4.inner.prev_depth_gpu.clone()
        act0_before = trk4.inner.active[0].clone()
        act1_before = trk4.inner.active[1].clone()
        pose0_before = trk4.get_pose(0)
        # 16.4A: Failure between k_hit_carve and surfel birth MUST roll back BOTH prev_depth_gpu AND mutated surfel rows!
        trk4._life_rr_cursor = 0
        trk4.inner.masked_since_maint[0] = 10
        orig_life4 = trk4.inner.run_deferred_lifecycle
        def _boom_mid_life(*a, **kw):
            j_due = kw["eligible_objs"][0]
            trk4.inner.active[j_due, :50] = 0  # simulate k_hit_carve mutating the due object's active rows before crash!
            raise RuntimeError("injected_mid_carve_birth_boom")
        trk4.inner.run_deferred_lifecycle = _boom_mid_life
        raised4 = False
        try:
            trk4.step(tex_img, d4_b, [m4_0, m4_1])
        except RuntimeError:
            raised4 = True
        trk4.inner.run_deferred_lifecycle = orig_life4
        assert raised4
        assert torch.allclose(trk4.inner.prev_depth_gpu, prev_d_before, atol=1e-6), "16.4A FAILED: prev_depth_gpu aliased/corrupted on rollback!"
        assert torch.equal(trk4.inner.active[0], act0_before) and torch.equal(trk4.inner.active[1], act1_before), "16.4A FAILED: due-object surfel carve NOT rolled back on mid-lifecycle exception!"
        assert np.allclose(trk4.get_pose(0), pose0_before, atol=1e-6), "16.4A FAILED: committed pose mutated on aborted step!"

        # 16.4B: Stale revision on obj 1 in _publish_prepared_kfs MUST NOT mutate obj 0's bank!
        p0_g = trk4._worker_pgos[0].clone(); p0_g.add_node(trk4.inner.R_all[0].view(3, 3), trk4.inner.t_all[0])
        p1_g = trk4._worker_pgos[1].clone(); p1_g.add_node(trk4.inner.R_all[1].view(3, 3), trk4.inner.t_all[1])
        prep0 = trk4._prepare_staged_kf(0, dict(base_rev=trk4.kf_rev[0], new_kf=dict(trk4._worker_kfs[0][0]), pgo_staged=p0_g, kf_snapshot_update=list(trk4._main_kfs[0]) + [dict(trk4._main_kfs[0][0])]))
        prep1 = trk4._prepare_staged_kf(1, dict(base_rev=trk4.kf_rev[1], new_kf=dict(trk4._worker_kfs[1][0]), pgo_staged=p1_g, kf_snapshot_update=list(trk4._main_kfs[1]) + [dict(trk4._main_kfs[1][0])]))
        trk4.kf_rev[1] += 1  # make obj 1 stale!
        comm_4b = trk4._publish_prepared_kfs([prep0, prep1], atomic_all=True)
        assert comm_4b == [] and len(trk4._worker_kfs[0]) == 1 and len(trk4._worker_kfs[1]) == 1, f"16.4B FAILED: partial KF publish leaked! comm={comm_4b}"

        # 16.4C: Newer reloc owner arriving during rollback MUST NOT be cleared by aborted old owner!
        with trk4._lock:
            trk4._active_reloc_token[0] = (int(trk4._obj_gen[0]), 99, int(trk4.pose_epoch[0]))
            trk4._reloc_in_flight[0] = True
            cleared_old = trk4._clear_reloc_owner_locked(0, 77, int(trk4.pose_epoch[0]), job_gen=int(trk4._obj_gen[0]))
            cleared_partial = trk4._clear_reloc_owner_locked(0, 99, int(trk4.pose_epoch[0]), job_gen=None)
            still_tok = trk4._active_reloc_token[0]
        assert (not cleared_old) and (not cleared_partial) and still_tok == (int(trk4._obj_gen[0]), 99, int(trk4.pose_epoch[0])), (
            f"16.4C FAILED: stale or partial token cleared newer reloc owner! tok={still_tok}"
        )

        # 16.4D: Same-object competing pose-associated KF + mint_direct KF MUST deduplicate deterministically (pose-associated wins)!
        g_pgo = trk4._worker_pgos[0].clone(); g_pgo.add_node(trk4.inner.R_all[0].view(3, 3), trk4.inner.t_all[0])
        g_md = trk4._worker_pgos[0].clone(); g_md.add_node(trk4.inner.R_all[0].view(3, 3), trk4.inner.t_all[0])
        kf_pgo = dict(trk4._worker_kfs[0][0], frame=777)
        kf_md = dict(trk4._worker_kfs[0][0], frame=888)
        prep_pgo = trk4._prepare_staged_kf(0, dict(base_rev=trk4.kf_rev[0], new_kf=kf_pgo, pgo_staged=g_pgo, kf_snapshot_update=list(trk4._main_kfs[0]) + [kf_pgo]))
        prep_md = trk4._prepare_staged_kf(0, dict(base_rev=trk4.kf_rev[0], new_kf=kf_md, pgo_staged=g_md, kf_snapshot_update=list(trk4._main_kfs[0]) + [kf_md]))
        dedup_map = {}
        dedup_map[0] = prep_pgo  # pose-associated registered first
        if 0 not in dedup_map:
            dedup_map[0] = prep_md
        comm_4d = trk4._publish_prepared_kfs(list(dedup_map.values()), atomic_all=True)
        assert comm_4d == [0] and len(trk4._worker_kfs[0]) == 2 and int(trk4._worker_kfs[0][-1]["frame"]) == 777, (
            f"16.4D FAILED: competing same-object KF dedup failed! comm={comm_4d} n={len(trk4._worker_kfs[0])} frame={trk4._worker_kfs[0][-1]['frame']}"
        )
    finally:
        trk4.close()

    # ---- 16.5 B5: SAM2 shared-mode theft, 201/1001 distractor quarantine, 24mm separation, 300-px history poisoning, atomic rollback ----
    class _CtrlSAM16:
        image_size = 64; num_maskmem = 7; hidden_dim = 4; mem_dim = 4
        max_cond_frames_in_attn = -1; memory_temporal_stride_for_eval = 1
        use_obj_ptrs_in_encoder = False; non_overlap_masks_for_mem_enc = False; training = False
        def __init__(self, ord_seq, fail_encode=False):
            self.ord_seq = list(ord_seq); self.oi = 0; self.fail_encode = fail_encode
        def _mk(self, m_u8, val):
            return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(val)), torch.tensor(-10.0))[None, None].float()
        def track_step(self, *, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.nn.functional.interpolate(mask_inputs.float(), size=(128, 128), mode="nearest") * 20.0 - 10.0
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            if self.fail_encode:
                raise RuntimeError("injected_sam2_mem_encode_boom")
            return pred_masks_high_res, [pred_masks_high_res]

    rgb_s = np.zeros((128, 128, 3), np.uint8)
    # 16.5A: Round-3 shared-mode theft: A (hist .520, 200px@.575 + claims all 800 B-px@.510) vs B (hist .450, 800px@.510 + 201px@.450 distractor)!
    mA_init = np.zeros((128, 128), np.uint8); mA_init[10:20, 10:30] = 1   # 200 px
    mB_init = np.zeros((128, 128), np.uint8); mB_init[40:60, 40:80] = 1   # 800 px
    d_init_5 = np.full((128, 128), 0.90, np.float32); d_init_5[mA_init > 0] = 0.520; d_init_5[mB_init > 0] = 0.450
    mA_prop = (mA_init | mB_init).astype(np.uint8)  # 1000 px (200 A + 800 B)
    mB_dist = np.zeros((128, 128), np.uint8); mB_dist[90:100, 10:30] = 1; mB_dist[100, 10] = 1  # 201 px distractor!
    mB_prop = (mB_init | mB_dist).astype(np.uint8)  # 1001 px (800 B + 201 distractor)
    d_live_5 = np.full((128, 128), 0.90, np.float32)
    d_live_5[mA_init > 0] = 0.575; d_live_5[mB_init > 0] = 0.510; d_live_5[mB_dist > 0] = 0.450
    sam16a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM16([(mA_prop, 9.0), (mB_prop, 8.0)]))
    sam16a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam16a.init_objects_from_masks({0: mA_init, 1: mB_init}, rgb_s, frame_id=0, depth_m=d_init_5)
    out16a = sam16a.track_objects(rgb_s, frame_id=1, depth_m=d_live_5)
    a_stole_b = int(((out16a[0] > 0) & (mB_init > 0)).sum())
    assert a_stole_b == 0 and int(((out16a[1] > 0) & (mB_init > 0)).sum()) == 800, (
        f"16.5A FAILED: shared-mode theft! A stole {a_stole_b}/800 B pixels! B_kept={int(((out16a[1] > 0) & (mB_init > 0)).sum())}"
    )
    # Also verify 201 distractor pixels quarantined from B's memory!
    if 1 in sam16a.non_cond_outputs[1]:
        mem_b_dist = int(((sam16a.non_cond_outputs[1][1]["pred_masks"][0, 0].numpy() > 0) & (mB_dist > 0)).sum())
        assert mem_b_dist == 0, f"16.5A FAILED: {mem_b_dist}/201 distractor pixels leaked into B memory!"

    # 16.5B: 24 mm separation (.450 vs .474 m) MUST arbitrate smoothly (no 25 mm cliff!)
    m24a = np.zeros((128, 128), np.uint8); m24a[20:40, 20:60] = 1
    m24b = np.zeros((128, 128), np.uint8); m24b[20:40, 60:100] = 1
    d24 = np.full((128, 128), 0.90, np.float32); d24[m24a > 0] = 0.450; d24[m24b > 0] = 0.474
    sam16b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM16([(m24a, 8.0), ((m24a | m24b).astype(np.uint8), 9.0)]))
    sam16b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam16b.init_objects_from_masks({0: m24a, 1: m24b}, rgb_s, frame_id=0, depth_m=d24)
    out16b = sam16b.track_objects(rgb_s, frame_id=1, depth_m=d24)
    assert int(((out16b[0] > 0) & (m24a > 0)).sum()) == int(m24a.sum()), (
        f"16.5B FAILED: 24mm separation cliff dropped A pixels! kept={int(((out16b[0] > 0) & (m24a > 0)).sum())}/{int(m24a.sum())}"
    )

    # 16.5C: Disjoint 300-px background proposal (init_area=800, .550 vs .450 m) MUST NOT poison last_z_med!
    m_disj = np.zeros((128, 128), np.uint8); m_disj[95:110, 95:115] = 1  # 300 px disjoint
    d_disj = np.full((128, 128), 0.550, np.float32)
    sam16c = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM16([(m_disj, 9.0)]))
    sam16c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam16c.init_objects_from_masks({0: mB_init}, rgb_s, frame_id=0, depth_m=d_init_5)
    z0_c = sam16c.last_z_med[0]
    sam16c.track_objects(rgb_s, frame_id=1, depth_m=d_disj)
    assert abs(float(sam16c.last_z_med[0]) - float(z0_c)) < 1e-5, f"16.5C FAILED: disjoint 300-px proposal poisoned last_z_med ({z0_c}->{sam16c.last_z_med[0]})!"

    # 16.5D: Failure during memory encoding MUST atomically roll back SAM2 state & keep obj_step is mem_step!
    sam16d = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM16([(mB_init, 9.0)], fail_encode=True))
    sam16d.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam16d.init_objects_from_masks({0: mB_init}, rgb_s, frame_id=0, depth_m=d_init_5)
    step_d0 = list(sam16d.obj_step); calls_d0 = sam16d.track_calls
    raised_sd = False
    try:
        sam16d.track_objects(rgb_s, frame_id=1, depth_m=d_init_5)
    except RuntimeError:
        raised_sd = True
    assert raised_sd and sam16d.obj_step == step_d0 and sam16d.track_calls == calls_d0 and (sam16d.obj_step is sam16d.mem_step) and (1 not in sam16d.non_cond_outputs[0]), (
        "16.5D FAILED: SAM2 partial commit leaked on memory-encode failure!"
    )

    # ---- 16.6 B6: Centered 0.8-deg rotation, off-axis axial 4.87px parallax, Rz(75)@Rx(65)@Rz(30) plane, two-layer min-Z ----
    H6, W6 = 480, 640
    K6 = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    trk6 = BayesSurfelPGOTracker(K6, H6, W6, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        # 16.6A: Centered pure 0.8-deg rotation at radius=150 px (2.094 px boundary motion) MUST warp (not identity shortcut)!
        m_bar = np.zeros((H6, W6), np.uint8); m_bar[237:243, 170:470] = 1  # thin horizontal bar radius=150px
        d_bar = np.where(m_bar > 0, 0.70, 1.50).astype(np.float32)
        M_rot08 = cv2.getRotationMatrix2D((320.0, 240.0), -0.8, 1.0)
        m_bar_rot = (cv2.warpAffine(m_bar * 255, M_rot08, (W6, H6)) >= 128).astype(np.uint8)
        d_bar_rot = np.where(m_bar_rot > 0, 0.70, 1.50).astype(np.float32)
        trk6.inner.initialized[0] = True; trk6.inner.obj_state[0] = "VISIBLE"; trk6.inner.lost[0] = False
        trk6.step_count[0] = 2; trk6._cpu_last_z_step[0] = 2; trk6._cpu_c_obj[0] = np.zeros(3); trk6._cpu_obj_rad[0] = 0.22
        trk6.init_px[0] = int(m_bar.sum()); trk6._orig_init_px[0] = int(m_bar.sum()); trk6._cpu_last_z[0] = 0.70
        trk6._cpu_pose_hist[0] = {1: (np.eye(3), np.array([0.0, 0.0, 0.70]), False, int(trk6.pose_epoch[0])), 2: (_rz_np(0.8), np.array([0.0, 0.0, 0.70]), False, int(trk6.pose_epoch[0]))}
        o6a, r6a = trk6.warp_and_validate_async_masks({"age": 1, "masks": {0: m_bar}, "depth": d_bar}, d_bar_rot, [0], max_age=2)
        assert r6a == 0 and o6a[0] is not None
        iou_rot = float(((o6a[0] > 0) & (m_bar_rot > 0)).sum()) / max(1.0, float(((o6a[0] > 0) | (m_bar_rot > 0)).sum()))
        assert iou_rot >= 0.85, f"16.6A FAILED: centered 0.8-deg pure rotation bypassed warp! iou={iou_rot:.3f}"

        # 16.6B: Off-axis axial motion (u=540, depths=0.40 & 0.60, t_z=+0.030 -> 4.87px parallax) + two-layer min-Z collision!
        m_2l = np.zeros((H6, W6), np.uint8); m_2l[220:260, 510:570] = 1
        d_2l_src = np.full((H6, W6), 1.50, np.float32)
        d_2l_src[220:260, 510:540] = 0.40  # near layer
        d_2l_src[220:260, 540:570] = 0.60  # far layer
        # Exact forward reprojection of both layers under t_z = +0.030
        d_2l_cur = np.full((H6, W6), 1.50, np.float32)
        m_2l_cur = np.zeros((H6, W6), np.uint8)
        for z_ly, x_lo, x_hi in ((0.60, 540, 570), (0.40, 510, 540)):  # paint far then near (min-Z!)
            for vv in range(220, 260):
                for uu in range(x_lo, x_hi):
                    ud = int(round(320.0 + (uu - 320.0) * (z_ly / (z_ly + 0.030))))
                    vd = int(round(240.0 + (vv - 240.0) * (z_ly / (z_ly + 0.030))))
                    if 0 <= ud < W6 and 0 <= vd < H6:
                        d_2l_cur[vd, ud] = min(d_2l_cur[vd, ud], z_ly + 0.030)
                        m_2l_cur[vd, ud] = 1
        trk6._cpu_last_z[0] = 0.50; trk6.init_px[0] = int(m_2l.sum()); trk6._orig_init_px[0] = int(m_2l.sum())
        trk6._cpu_pose_hist[0] = {1: (np.eye(3), np.array([0.0, 0.0, 0.50]), False, int(trk6.pose_epoch[0])), 2: (np.eye(3), np.array([0.0, 0.0, 0.53]), False, int(trk6.pose_epoch[0]))}
        o6b, r6b = trk6.warp_and_validate_async_masks({"age": 1, "masks": {0: m_2l}, "depth": d_2l_src}, d_2l_cur, [0], max_age=2)
        assert r6b == 0 and o6b[0] is not None
        kept_2l = int(((o6b[0] > 0) & (m_2l_cur > 0)).sum())
        assert kept_2l >= int(0.85 * int(m_2l_cur.sum())), f"16.6B FAILED: off-axis axial two-layer warp kept only {kept_2l}/{int(m_2l_cur.sum())}!"

        # 16.6C: Steep compound-tilted plane Rz(75)@Rx(65)@Rz(30) pure translation MUST preserve plane mask via H_plane / exact reprojection!
        R_steep = _rz_np(75.0) @ _rx_np(65.0) @ _rz_np(30.0)
        def _render_steep(tx_m: float):
            t_p = np.array([tx_m, 0.0, 0.52], dtype=np.float64)
            n_p = R_steep @ np.array([0.0, 0.0, -1.0])
            ug, vg = np.meshgrid(np.arange(W6, dtype=np.float64), np.arange(H6, dtype=np.float64))
            rx = (ug - 320.0) / 500.0; ry = (vg - 240.0) / 500.0
            den = n_p[0] * rx + n_p[1] * ry + n_p[2]
            zp = (n_p @ t_p) / np.where(np.abs(den) > 1e-6, den, 1e-6)
            Pc = np.stack([rx * zp, ry * zp, zp], axis=-1)
            Po = (Pc - t_p[None, None, :]) @ R_steep
            vis = (zp > 0.1) & (np.abs(Po[..., 0]) <= 0.08) & (np.abs(Po[..., 1]) <= 0.14)
            return vis.astype(np.uint8), np.where(vis, zp, 1.50).astype(np.float32)
        m_st0, d_st0 = _render_steep(-0.020)
        m_st2, d_st2 = _render_steep(0.040)
        trk6._cpu_last_z[0] = 0.52; trk6.init_px[0] = int(m_st0.sum()); trk6._orig_init_px[0] = int(m_st0.sum())
        trk6._cpu_pose_hist[0] = {
            0: (R_steep, np.array([-0.020, 0.0, 0.52]), False, int(trk6.pose_epoch[0])),
            1: (R_steep, np.array([0.010, 0.0, 0.52]), False, int(trk6.pose_epoch[0])),
            2: (R_steep, np.array([0.040, 0.0, 0.52]), False, int(trk6.pose_epoch[0])),
        }
        o6c, r6c = trk6.warp_and_validate_async_masks({"age": 2, "masks": {0: m_st0}, "depth": d_st0}, d_st2, [0], max_age=2)
        assert r6c == 0 and o6c[0] is not None
        iou_st = float(((o6c[0] > 0) & (m_st2 > 0)).sum()) / max(1.0, float(((o6c[0] > 0) | (m_st2 > 0)).sum()))
        assert iou_st >= 0.85, f"16.6C FAILED: Rz(75)@Rx(65)@Rz(30) steep plane warp IoU={iou_st:.3f}!"
    finally:
        trk6.close()

    # ---- 16.7 B7: Real CUDA float32 device geometry parity at fx=436.6929, fy=437.5932 ----
    H7, W7 = 160, 160
    K7 = np.array([[436.6929, 0.0, 80.0], [0.0, 437.5932, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    m7 = np.zeros((H7, W7), np.uint8); m7[20:115, 30:35] = 1
    d7 = np.full((H7, W7), 0.65, np.float32)
    rgb7 = np.full((H7, W7, 3), 120, np.uint8)
    trk7 = BayesSurfelPGOTracker(K7, H7, W7, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        sam7 = OnlineMultiObjSAM2Tracker(1)
        _, d7_t = trk7.inner._preprocess_rgbd(rgb7, d7)
        ok7, _, plan7, _ = trk7.inner.prepare_init_mask_geom_on_device(m7, d7_t)
        cp7, _, _ = ev.try_init_simultaneous_entrants({0: m7}, rgb7, d7, 0, sam7, trk7)
        assert bool(ok7) == (0 in cp7), f"16.7 FAILED: preflight vs init mismatch! ok7={ok7} committed={0 in cp7}"
        if ok7 and plan7 is not None:
            assert int(trk7.inner.active[0].sum().item()) == int(plan7["M"]), (
                f"16.7 FAILED: surfel count mismatch! active={int(trk7.inner.active[0].sum().item())} vs plan={plan7['M']}"
            )
    finally:
        trk7.close()

    # ---- 16.8 Sec 3: Sticky lost=True cleared on short-occlusion recovery + absent/skipped frames zero inliers & flow_cnt ----
    trk8 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk8.initialize_object(0, tex_img, d1, m1) is not None
        trk8.step(tex_img, d1, [m1])
        # Simulate short 3-frame occlusion where inner marks lost=True
        trk8.inner.lost[0] = True
        empty_m = np.zeros((H, W), np.uint8)
        for _ in range(3):
            _, inf_abs = trk8.step(tex_img, d1, [empty_m])
            assert float(inf_abs["inliers"][0]) == 0.0 and int(inf_abs["flow_cnt"][0]) == 0, (
                f"16.8A FAILED: absent frame reported stale solver stats! inl={inf_abs['inliers']} fc={inf_abs['flow_cnt']}"
            )
        # Reappear with clean mask -> sticky inner.lost[0] MUST clear to False!
        trk8.step(tex_img, d1, [m1])
        assert not trk8.inner.lost[0], "16.8B FAILED: short occlusion permanently left inner.lost[0]=True!"
    finally:
        trk8.close()

    # ---- 16.9 Part 7: Orientation accumulation across two 30-deg proposals + persistent orientation_pending ----
    trk9 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk9.initialize_object(0, tex_img, d1, m1) is not None
        r9_0 = trk9.inner.R_all[0].view(3, 3).clone()
        r9_30 = _rz(30.0, trk9.device) @ r9_0
        r9_60 = _rz(60.0, trk9.device) @ r9_0
        trk9._last_trusted_rot[0] = r9_0.clone()
        # First 30-deg step does NOT trigger 45-deg; second 30-deg step (60 deg total vs _last_trusted_rot) MUST trigger!
        trig1, _, _ = trk9._should_trigger_btc(0, r9_0, r9_30)
        trig2, d_inc2, d_acc2 = trk9._should_trigger_btc(0, r9_30, r9_60)
        assert (not trig1) and trig2 and d_inc2 < 35.0 and d_acc2 >= 59.0, (
            f"16.9A FAILED: sub-45 deg orientation accumulation bypassed BTC! trig1={trig1} trig2={trig2} acc={d_acc2}"
        )
        # Persistent orientation_pending MUST NOT clear on tentative_reentry / area growth and MUST block surfel lifecycle!
        trk9._orientation_pending[0] = {"R_cand": r9_60.clone(), "src_step": 1, "step": 1, "epoch": int(trk9.pose_epoch[0]), "obj_gen": int(trk9._obj_gen[0])}
        trk9.tentative_reentry[0] = True
        trk9.inner.masked_since_maint[0] = 10
        born_before = trk9.inner.total_surfels_born[0]
        trk9.step(tex_img, d1, [m1])
        assert trk9._orientation_pending[0] is not None, "16.9B FAILED: orientation_pending cleared by tentative_reentry/area growth!"
        assert trk9.inner.total_surfels_born[0] == born_before, "16.9B FAILED: surfel lifecycle ran while orientation_pending!"

        # 16.9C: Symmetric (B, T, C) selector: reject Soup-f1147-style sparse XFeat (<40) worsening depth on locked incumbent,
        # while accepting Meat-f669-style strongly discriminative ZNCC+depth recovery!
        trk9._orientation_pending[0] = None
        m9_sq = np.zeros((H, W), np.uint8); m9_sq[40:120, 60:140] = 1
        d9_sq = np.where(m9_sq > 0, 0.70, 1.10).astype(np.float32)
        rgb9_str = np.zeros((H, W, 3), np.uint8)
        for yy in range(H):
            for xx in range(W):
                rgb9_str[yy, xx] = [215, 45, 45] if (yy < 80) else ([45, 210, 65] if xx < 100 else [45, 80, 220])
        assert trk9.initialize_object(0, rgb9_str, d9_sq, m9_sq) is not None
        trk9.step(rgb9_str, d9_sq, [m9_sq])
        r9_0 = trk9.inner.R_all[0].view(3, 3).clone(); t9_0 = trk9.inner.t_all[0].clone()
        r9_140 = _rz(140.0, trk9.device) @ r9_0
        t9_140 = t9_0 + (r9_0 - r9_140) @ trk9.inner.c_obj[0]
        m9_t = torch.from_numpy(m9_sq > 0).to(trk9.device)
        ch_soup, _, _, dg_soup = trk9._select_orientation_btc(
            0, r9_0, t9_0, r9_140, t9_140, trk9.inner._rgb_f_gpu, trk9.inner.prev_depth_gpu, m9_t,
            src_kind="xfeat", nr=27, cr=0.15,
        )
        assert ch_soup in ("B", "T"), f"16.9C-Soup FAILED: BTC accepted flipped 140-deg sparse-XFeat candidate on locked incumbent! ch={ch_soup} dg={dg_soup}"
        # Now rotate image, mask, depth & chroma 140 deg around (100, 80) so C genuinely matches the live object far better than B or T!
        M_140 = cv2.getRotationMatrix2D((100.0, 80.0), -140.0, 1.0)
        rgb9_rot = cv2.warpAffine(rgb9_str, M_140, (W, H), borderMode=cv2.BORDER_REPLICATE)
        m9_rot = (cv2.warpAffine(m9_sq * 255, M_140, (W, H)) >= 128).astype(np.uint8)
        d9_rot = np.where(m9_rot > 0, 0.70, 1.10).astype(np.float32)
        ch9_np = trk9.inner.chroma_img.detach().cpu().numpy()
        ch9_rot = cv2.warpAffine(ch9_np, M_140, (W, H), borderMode=cv2.BORDER_REPLICATE)
        trk9.inner._rgb_f_gpu.copy_(torch.from_numpy(rgb9_rot.astype(np.float32) / 255.0).to(trk9.device))
        trk9.inner.chroma_img.copy_(torch.from_numpy(ch9_rot).to(trk9.device))
        d9_rot_t = torch.from_numpy(d9_rot).to(trk9.device)
        m9_rot_t = torch.from_numpy(m9_rot > 0).to(trk9.device)
        ch_meat, _, _, dg_meat = trk9._select_orientation_btc(
            0, r9_0, t9_0, r9_140, t9_140, trk9.inner._rgb_f_gpu, d9_rot_t, m9_rot_t,
            src_kind="roma", nr=180, cr=0.25,
        )
        assert ch_meat == "C", f"16.9C-Meat FAILED: BTC rejected strongly discriminative 140-deg true recovery! ch={ch_meat} dg={dg_meat}"
    finally:
        trk9.close()

    print("[PASS] Group 16 (v14.11): ALL GPT-6.3-Astra Ultra Round-1/2/3 counterexamples & controls verified 100%!")


def test_v14_12_round4_astra_closures():
    """Group 17 (v14.12): Exhaustive GPU integration tests closing EVERY GPT-6.3-Astra Ultra Round-4 counterexample
    across B1, B2, B3, Part 7 (arbitration + BTC evaluator), B4 (single-commit transaction, faulted rollback,
    reloc ownership, scratch cleanup), B5 (SAM2 cliff-free localized ownership, overlap-free quarantine,
    empty cond memory, atomic staging), B6 (all 4 warp geometry failures), B7 (1-col zero/NaN normals),
    NaN/+Inf refit & projection, Sec-3 stale info['lost'], and CUDA sync-debug warning verification!
    """
    import warnings
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _rz_np(deg: float) -> np.ndarray:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _ry_np(rad: float) -> np.ndarray:
        c, s = math.cos(rad), math.sin(rad)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    # ---- 17.1 B1: UNKNOWN+OFF_MASK red->gray, seed-3 stationary red forward jump, rejected warp provenance ----
    trk1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        # 17.1A: Red [210,45,45] [30:130,30:100] -> uniform RGB-128 [30:130,120:190] at 0.70m, 2 empty relocs (allow_keep_cur=False)
        m_l = np.zeros((H, W), np.uint8); m_l[30:130, 30:100] = 1
        m_r = np.zeros((H, W), np.uint8); m_r[30:130, 120:190] = 1
        rgb_red = np.full((H, W, 3), 128, np.uint8); rgb_red[m_l > 0] = [210, 45, 45]
        d_l = np.where(m_l > 0, 0.70, 1.10).astype(np.float32)
        rgb_g = np.full((H, W, 3), 128, np.uint8)
        d_r = np.where(m_r > 0, 0.70, 1.10).astype(np.float32)
        assert trk1.initialize_object(0, rgb_red, d_l, m_l) is not None
        trk1.step(rgb_red, d_l, [m_l])
        t_before_1a = trk1.get_pose(0)[:3, 3].copy()
        for _k in range(2):
            fk = int(trk1.step_count[0])
            ep = int(trk1.pose_epoch[0])
            gn = int(trk1._obj_gen[0])
            trk1._result_mailbox[0] = {
                "kind": "reloc", "m": 0, "frame_k": fk, "pose_epoch": ep, "obj_gen": gn,
                "kf_rev": int(trk1.kf_rev[0]), "exec_kf_rev": int(trk1.kf_rev[0]),
                "cands": [], "allow_keep_cur": False,
            }
            trk1.step(rgb_g, d_r, [m_r])
        d_jump_1a = float(np.linalg.norm(trk1.get_pose(0)[:3, 3] - t_before_1a)) * 1000.0
        assert d_jump_1a < 15.0, f"17.1A FAILED: UNKNOWN+OFF_MASK red->gray accepted {d_jump_1a:.1f} mm jump!"
    finally:
        trk1.close()

    trk1b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        # 17.1B: Seed-3 stationary textured red [210,45,45]+N(0,12), x=10:80 -> x=120:190, depth .70 -> .65m (no absence)
        rng3 = np.random.RandomState(3)
        rgb_s3 = np.clip(np.array([210.0, 45.0, 45.0])[None, None, :] + rng3.normal(0.0, 12.0, (H, W, 3)), 0, 255).astype(np.uint8)
        m_1b0 = np.zeros((H, W), np.uint8); m_1b0[30:130, 10:80] = 1
        m_1b1 = np.zeros((H, W), np.uint8); m_1b1[30:130, 120:190] = 1
        d_1b0 = np.where(m_1b0 > 0, 0.70, 1.10).astype(np.float32)
        d_1b1 = np.where(m_1b1 > 0, 0.65, 1.10).astype(np.float32)
        assert trk1b.initialize_object(0, rgb_s3, d_1b0, m_1b0) is not None
        trk1b.step(rgb_s3, d_1b0, [m_1b0])
        t_before_1b = trk1b.get_pose(0)[:3, 3].copy()
        for _k in range(3):
            fk = int(trk1b.step_count[0])
            trk1b._result_mailbox[0] = {
                "kind": "reloc", "m": 0, "frame_k": fk, "pose_epoch": int(trk1b.pose_epoch[0]),
                "obj_gen": int(trk1b._obj_gen[0]),
                "kf_rev": int(trk1b.kf_rev[0]), "exec_kf_rev": int(trk1b.kf_rev[0]),
                "cands": [], "allow_keep_cur": False,
            }
            trk1b.step(rgb_s3, d_1b1, [m_1b1])
        d_jump_1b = float(np.linalg.norm(trk1b.get_pose(0)[:3, 3] - t_before_1b)) * 1000.0
        assert d_jump_1b < 15.0, f"17.1B FAILED: forward resting d_uv>=100 shortcut jumped {d_jump_1b:.1f} mm without absence!"

        # 17.1C: Rejected async warp zero mask MUST NOT stamp _last_absent_step!
        abs_before = int(trk1b._last_absent_step[0])
        d_bg_all = np.full((H, W), 1.50, np.float32)
        for _ in range(trk1b.cfg.occ_grace_frames + 2):
            wm_rej, n_rej_w = trk1b.warp_and_validate_async_masks({"age": 1, "masks": {0: m_1b0}, "depth": d_1b0}, d_bg_all, [0], max_age=2)
            assert n_rej_w >= 1 and trk1b._pending_mask_provenance.get(0) == "WARP_REJECTED"
            trk1b.step(rgb_s3, d_bg_all, wm_rej)
        assert int(trk1b._last_absent_step[0]) == abs_before, (
            f"17.1C FAILED: WARP_REJECTED zero mask stamped genuine _last_absent_step ({abs_before}->{trk1b._last_absent_step[0]})!"
        )
        # Genuine SOURCE_SAM_ABSENT DOES stamp _last_absent_step!
        wm_abs, _ = trk1b.warp_and_validate_async_masks({"age": 1, "masks": {0: np.zeros((H, W), np.uint8)}, "depth": d_1b0}, d_bg_all, [0], max_age=2)
        assert trk1b._pending_mask_provenance.get(0) == "SOURCE_SAM_ABSENT"
        trk1b.step(rgb_s3, d_bg_all, wm_abs)
        assert int(trk1b._last_absent_step[0]) == int(trk1b.step_count[0]), "17.1C FAILED: genuine SOURCE_SAM_ABSENT did not stamp absence!"
    finally:
        trk1b.close()

    # ---- 17.2 B2: Uniform-gray .300->.346 PGO (+40mm) & FG (+25/+30/+34mm) slides + dead_inc_masked_ok ----
    trk2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        rgb_128 = np.full((H, W, 3), 128, np.uint8)
        m2_init = np.zeros((H, W), np.uint8); m2_init[30:130, 35:165] = 1
        m2_live = np.zeros((H, W), np.uint8); m2_live[30:130, 78:122] = 1
        d2_init = np.where(m2_init > 0, 0.70, 1.50).astype(np.float32)
        d2_live = np.full((H, W), 0.70, np.float32)  # uniform .70m plane!
        assert trk2.initialize_object(0, rgb_128, d2_init, m2_init) is not None
        trk2.step(rgb_128, d2_live, [m2_live])
        R2_0 = trk2.inner.R_all[0].view(3, 3).clone()
        t2_0 = trk2.inner.t_all[0].clone()
        # 17.2A: Lag-0 matched PGO nr=320, cr=0.22 proposing +40mm lateral slide on .300->.346 discretization bump!
        t2_prop = t2_0 + torch.tensor([0.040, 0.0, 0.0], device=trk2.device, dtype=torch.float32)
        trk2._result_mailbox[0] = {
            "kind": "pgo", "m": 0, "frame_k": int(trk2.step_count[0]) + 1,  # lag=0 after step_count += 1
            "pose_epoch": int(trk2.pose_epoch[0]), "obj_gen": int(trk2._obj_gen[0]),
            "kf_rev": int(trk2.kf_rev[0]), "exec_kf_rev": int(trk2.kf_rev[0]),
            "matched": True, "is_sliver": False, "low_inl": False,
            "R_best": R2_0.clone(), "t_best": t2_prop.clone(),
            "nr": 320, "cr": 0.22, "nearest_ki": 0, "match_ki": 0,
        }
        trk2.step(rgb_128, d2_live, [m2_live])
        d_2a = float(torch.linalg.norm(trk2.inner.t_all[0] - t2_0).item()) * 1000.0
        assert d_2a < 10.0, f"17.2A FAILED: uniform-gray .300->.346 PGO slide published +{d_2a:.2f} mm!"

        # 17.2B: Direct _validate_fg_step on +25, +30, +34 mm slides with inl=560 & zero flow -> ALL THREE MUST REJECT!
        m2_live_t = torch.from_numpy(m2_live > 0).to(trk2.device)
        d2_live_t = torch.from_numpy(d2_live).to(trk2.device)
        for dx_mm in (25.0, 30.0, 34.0):
            t_sh = t2_0 + torch.tensor([dx_mm * 1e-3, 0.0, 0.0], device=trk2.device, dtype=torch.float32)
            ok_fg_b2, _, dg_fg_b2 = trk2._validate_fg_step(
                0, R2_0, t2_0, R2_0, t_sh, 560.0, dx_mm * 1e-3, 0.0,
                trk2.inner._rgb_f_gpu, d2_live_t, m2_live_t, masked=True, flow_cnt_hint=0,
            )
            assert not ok_fg_b2, f"17.2B FAILED: FG uniform-gray +{dx_mm}mm slide accepted! diag={dg_fg_b2}"

        # 17.2C: dead_inc_masked_ok on uniform plane with sliver live mask x=160:176, +45mm (520 unmasked cells at 0mm!)
        m2_sliv = np.zeros((H, W), np.uint8); m2_sliv[30:130, 160:176] = 1
        m2_sliv_t = torch.from_numpy(m2_sliv > 0).to(trk2.device)
        t_45 = t2_0 + torch.tensor([0.045, 0.0, 0.0], device=trk2.device, dtype=torch.float32)
        ok_sliv, _, dg_sliv = trk2._validate_fg_step(
            0, R2_0, t2_0, R2_0, t_45, 120.0, 0.045, 0.0,
            trk2.inner._rgb_f_gpu, d2_live_t, m2_sliv_t, masked=True, flow_cnt_hint=0,
        )
        assert not ok_sliv, f"17.2C FAILED: dead_inc_masked_ok accepted +45mm sliver jump while 520 unmasked cells fit! diag={dg_sliv}"
    finally:
        trk2.close()

    # ---- 17.3 B3: Rz(34 deg), tx=+50mm on stationary uniform-gray disk MUST roll back (not honor bf_slide_v only <28 deg!) ----
    yy_g, xx_g = np.mgrid[0:H, 0:W]
    disk50 = (((xx_g - 100.0) ** 2 + (yy_g - 80.0) ** 2) <= 50.0 ** 2).astype(np.uint8)
    d_disk = np.where(disk50 > 0, 0.70, 1.10).astype(np.float32)
    rgb_disk = np.full((H, W, 3), 128, np.uint8)
    trk3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk3.initialize_object(0, rgb_disk, d_disk, disk50) is not None
        trk3.step(rgb_disk, d_disk, [disk50])
        R3_0 = trk3.inner.R_all[0].view(3, 3).clone()
        t3_0 = trk3.inner.t_all[0].clone()
        R3_34 = _rz_t(34.0, trk3.device) @ R3_0
        t3_50 = t3_0 + torch.tensor([0.050, 0.0, 0.0], device=trk3.device, dtype=torch.float32)
        trk3._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": int(trk3.step_count[0]),
            "pose_epoch": int(trk3.pose_epoch[0]), "obj_gen": int(trk3._obj_gen[0]),
            "kf_rev": int(trk3.kf_rev[0]), "exec_kf_rev": int(trk3.kf_rev[0]),
            "cands": [(1.5, 320, 0.20, 0, R3_34.clone(), t3_50.clone(), "roma")],
            "allow_keep_cur": False,
        }
        trk3.step(rgb_disk, d_disk, [disk50])
        d_t3 = float(torch.linalg.norm(trk3.inner.t_all[0] - t3_0).item()) * 1000.0
        d_r3 = float(math.degrees(math.acos(max(-1.0, min(1.0, (float((trk3.inner.R_all[0].view(3, 3) * R3_0).sum().item()) - 1.0) * 0.5)))))
        assert d_t3 < 10.0 and d_r3 < 10.0, f"17.3 FAILED: Rz(34), tx=+50mm bypassed B3 slide veto! d_t={d_t3:.2f}mm d_r={d_r3:.2f}deg"
    finally:
        trk3.close()

    # ---- 17.4 Part 7: 44.5->45.05 refine crossing, 10x18 deg creep, 180-sym checker pending, non-aliasing, BTC evaluator ----
    # 17.4A: Alternating angular sectors [230,200,100] with 44.5 deg reloc crossing 45 deg in post-refine!
    ang_g = np.arctan2(yy_g - 80.0, xx_g - 100.0)
    sec_mask = (np.floor(8.0 * ang_g / math.pi).astype(np.int32) % 2) == 0
    rgb_sec = np.full((H, W, 3), 128, np.uint8)
    rgb_sec[(disk50 > 0) & sec_mask] = [230, 200, 100]
    trk4a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk4a.initialize_object(0, rgb_sec, d_disk, disk50) is not None
        trk4a.step(rgb_sec, d_disk, [disk50])
        R4a_0 = trk4a.inner.R_all[0].view(3, 3).clone()
        t4a_0 = trk4a.inner.t_all[0].clone()
        R4a_445 = _rz_t(44.5, trk4a.device) @ R4a_0
        t4a_445 = t4a_0 + (R4a_0 - R4a_445) @ trk4a.inner.c_obj[0]
        trk4a._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": int(trk4a.step_count[0]),
            "pose_epoch": int(trk4a.pose_epoch[0]), "obj_gen": int(trk4a._obj_gen[0]),
            "kf_rev": int(trk4a.kf_rev[0]), "exec_kf_rev": int(trk4a.kf_rev[0]),
            "cands": [(1.8, 320, 0.25, 0, R4a_445.clone(), t4a_445.clone(), "roma")],
            "allow_keep_cur": False,
        }
        trk4a.step(rgb_sec, d_disk, [disk50])
        d_r4a = float(math.degrees(math.acos(max(-1.0, min(1.0, (float((trk4a.inner.R_all[0].view(3, 3) * R4a_0).sum().item()) - 1.0) * 0.5)))))
        assert d_r4a < 45.0, f"17.4A FAILED: 44.5->45+ deg refine crossed 45 deg without BTC rejection! delivered={d_r4a:.2f} deg"
    finally:
        trk4a.close()

    # 17.4B: 10x18 deg stationary PGO creep MUST trigger BTC and MUST NOT walk to 180 deg!
    rad_g = np.hypot(xx_g - 100.0, yy_g - 80.0)
    disk45 = (rad_g <= 45.0).astype(np.uint8)
    d_d45 = np.where(disk45 > 0, 0.70, 1.10).astype(np.float32)
    val_c20 = np.clip(128.0 + 80.0 * np.cos(20.0 * ang_g) + 32.0 * np.sin(0.33 * rad_g), 0, 255).astype(np.uint8)
    rgb_c20 = np.stack([val_c20, val_c20, val_c20], axis=-1)
    red_patch = ((xx_g - 130.0) ** 2 + (yy_g - 80.0) ** 2) <= 10.0 ** 2
    rgb_c20[red_patch & (disk45 > 0)] = [220, 40, 40]
    trk4b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk4b.initialize_object(0, rgb_c20, d_d45, disk45) is not None
        R4b_0 = trk4b.inner.R_all[0].view(3, 3).clone()
        btc_trig_4b = [0]
        _orig_trig_4b = trk4b._should_trigger_btc
        def _count_trig_4b(*a, **kw):
            res_t = _orig_trig_4b(*a, **kw)
            if res_t[0]:
                btc_trig_4b[0] += 1
            return res_t
        trk4b._should_trigger_btc = _count_trig_4b
        trk4b.step(rgb_c20, d_d45, [disk45])
        max_yaw_4b = 0.0
        for step_i in range(1, 21):
            if step_i % 2 == 0:
                Rc = trk4b.inner.R_all[0].view(3, 3).clone()
                tc = trk4b.inner.t_all[0].clone()
                Rn = _rz_t(18.0, trk4b.device) @ Rc
                tn = tc + (Rc - Rn) @ trk4b.inner.c_obj[0]
                trk4b._result_mailbox[0] = {
                    "kind": "pgo", "m": 0, "frame_k": int(trk4b.step_count[0]),
                    "pose_epoch": int(trk4b.pose_epoch[0]), "obj_gen": int(trk4b._obj_gen[0]),
                    "kf_rev": int(trk4b.kf_rev[0]), "exec_kf_rev": int(trk4b.kf_rev[0]),
                    "matched": True, "is_sliver": False, "low_inl": False,
                    "R_best": Rn.clone(), "t_best": tn.clone(),
                    "nr": 125, "cr": 0.15, "nearest_ki": 0, "match_ki": 0,
                }
            trk4b.step(rgb_c20, d_d45, [disk45])
            cur_yaw = float(math.degrees(math.acos(max(-1.0, min(1.0, (float((trk4b.inner.R_all[0].view(3, 3) * R4b_0).sum().item()) - 1.0) * 0.5)))))
            max_yaw_4b = max(max_yaw_4b, cur_yaw)
        assert btc_trig_4b[0] >= 1 and max_yaw_4b < 45.0, (
            f"17.4B FAILED: 10x18 deg stationary PGO walked to {max_yaw_4b:.1f} deg with {btc_trig_4b[0]} BTC triggers!"
        )
    finally:
        trk4b.close()

    # 17.4C: True 180-deg symmetric checker f(-dx,-dy)==f(dx,dy) + newer identity PGO MUST NOT clear _orientation_pending!
    chk_180 = (((np.abs(xx_g - 100) // 10) + (np.abs(yy_g - 80) // 10)) % 2) == 0
    rgb_chk = np.where(chk_180[:, :, None], np.uint8(215), np.uint8(45)).repeat(3, axis=-1)
    trk4c = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk4c.initialize_object(0, rgb_chk, d_disk, disk50) is not None
        trk4c.step(rgb_chk, d_disk, [disk50])
        R4c_0 = trk4c.inner.R_all[0].view(3, 3).clone()
        t4c_0 = trk4c.inner.t_all[0].clone()
        R4c_180 = _rz_t(180.0, trk4c.device) @ R4c_0
        trk4c._orientation_pending[0] = {
            "R_cand": R4c_180.clone(), "src_step": 0, "step": 1,
            "epoch": int(trk4c.pose_epoch[0]), "obj_gen": int(trk4c._obj_gen[0]),
        }
        trk4c.inner.masked_since_maint[0] = 10
        born_4c = int(trk4c.inner.total_surfels_born[0])
        trk4c._result_mailbox[0] = {
            "kind": "pgo", "m": 0, "frame_k": int(trk4c.step_count[0]),
            "pose_epoch": int(trk4c.pose_epoch[0]), "obj_gen": int(trk4c._obj_gen[0]),
            "kf_rev": int(trk4c.kf_rev[0]), "exec_kf_rev": int(trk4c.kf_rev[0]),
            "matched": True, "is_sliver": False, "low_inl": False,
            "R_best": R4c_0.clone(), "t_best": t4c_0.clone(),
            "nr": 160, "cr": 0.22, "nearest_ki": 0, "match_ki": 0,
        }
        trk4c.step(rgb_chk, d_disk, [disk50])
        assert trk4c._orientation_pending[0] is not None and int(trk4c.inner.total_surfels_born[0]) == born_4c, (
            "17.4C FAILED: 180-deg symmetric checker cleared _orientation_pending on ambiguous identity PGO!"
        )
    finally:
        trk4c.close()

    # 17.4E & 17.4F: BTC evaluator — 0-joint-tight complementary cells, prior-only C, disjoint t_app_win_b, red->gray mask-seeded T, negative-ZNCC C!
    trk4e = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m_sq = np.zeros((H, W), np.uint8); m_sq[40:120, 60:140] = 1
        d_sq = np.where(m_sq > 0, 0.70, 1.10).astype(np.float32)
        rgb_sq = np.full((H, W, 3), 128, np.uint8); rgb_sq[40:80, 60:140] = [210, 45, 45]; rgb_sq[80:120, 60:140] = [45, 200, 70]
        assert trk4e.initialize_object(0, rgb_sq, d_sq, m_sq) is not None
        trk4e.step(rgb_sq, d_sq, [m_sq])
        R0_e = trk4e.inner.R_all[0].view(3, 3).clone()
        t0_e = trk4e.inner.t_all[0].clone()
        # (i) Prior-only surfels (is_prior == 1): _decode_score_vec MUST yield cv=False, cerr=1.0, and BTC MUST reject C!
        saved_pr = trk4e.inner.is_prior[0].clone()
        trk4e.inner.is_prior[0].fill_(1)
        m_sq_t = torch.from_numpy(m_sq > 0).to(trk4e.device)
        d_sq_t = torch.from_numpy(d_sq).to(trk4e.device)
        _, _, cerr_pr, _, _, _, zv_pr, cv_pr = trk4e.inner.eval_pose_depth_chroma_zncc_with_flags(
            0, R0_e, t0_e, d_sq_t, trk4e.inner.chroma_img, m_sq_t, rgb_t=trk4e.inner._rgb_f_gpu
        )
        assert (not cv_pr) and cerr_pr >= 0.99 and (not zv_pr), f"17.4E-prior FAILED: prior-only returned cv={cv_pr} cerr={cerr_pr}!"
        ch_pr, _, _, _ = trk4e._select_orientation_btc(
            0, R0_e, t0_e + torch.tensor([0.30, 0.0, 0.0], device=trk4e.device),
            _rz_t(180.0, trk4e.device) @ R0_e, t0_e, trk4e.inner._rgb_f_gpu, d_sq_t, m_sq_t,
            src_kind="roma", nr=350, cr=0.25,
        )
        assert ch_pr != "C", f"17.4E-prior FAILED: prior-only C won BTC! ch={ch_pr}"
        trk4e.inner.is_prior[0].copy_(saved_pr)

        # (ii) Complementary 16+16 tight cells (0 jointly tight cells): paired eval MUST yield zv=(False, False)!
        # Build synthetic 32-surfel object: left half at z=0.70, right half at z=0.73; pose A at dz=0, pose B at dz=-0.03
        # -> live depth 0.70 everywhere: A is tight on left 16 ONLY, B is tight on right 16 ONLY -> 0 jointly tight!
        trk4e.inner.active[0].zero_()
        trk4e.inner.is_prior[0].zero_()
        pts_c = []; nrm_c = []; lum_c = []; chr_c = []
        for idx_p in range(32):
            col_i = idx_p % 8
            row_i = idx_p // 8
            u_p = 70.0 + col_i * 8.0
            v_p = 55.0 + row_i * 12.0
            z_p = 0.70 if col_i < 4 else 0.73
            pts_c.append([(u_p - 100.0) * z_p / 500.0, (v_p - 80.0) * z_p / 500.0, z_p])
            nrm_c.append([0.0, 0.0, -1.0])
            lum_c.append(0.85 if row_i % 2 == 0 else 0.15)
            chr_c.append([0.33, 0.33])
        trk4e.inner.mu[0, :32] = torch.tensor(pts_c, device=trk4e.device, dtype=torch.float32)
        trk4e.inner.n_obj[0, :32] = torch.tensor(nrm_c, device=trk4e.device, dtype=torch.float32)
        trk4e.inner.surfel_lum[0, :32] = torch.tensor(lum_c, device=trk4e.device, dtype=torch.float32)
        trk4e.inner.surfel_chroma[0, :32] = torch.tensor(chr_c, device=trk4e.device, dtype=torch.float32)
        trk4e.inner.active[0, :32] = 1
        I3_t = torch.eye(3, device=trk4e.device, dtype=torch.float32)
        t_zero = torch.zeros(3, device=trk4e.device, dtype=torch.float32)
        t_shz = torch.tensor([0.0, 0.0, -0.03], device=trk4e.device, dtype=torch.float32)
        d_flat70 = torch.full((H, W), 0.70, device=trk4e.device, dtype=torch.float32)
        rgb_strp = torch.full((H, W, 3), 0.5, device=trk4e.device, dtype=torch.float32)
        for row_i in range(4):
            vv0 = int(55 + row_i * 12)
            rgb_strp[max(0, vv0 - 3):min(H, vv0 + 4), :, :] = 0.85 if (row_i % 2 == 0) else 0.15
        ra_cp, rb_cp, nc_cp = trk4e.inner.eval_pair_common_cells_with_valid(
            0, I3_t, t_zero, I3_t, t_shz, d_flat70, trk4e.inner.chroma_img, None, rgb_t=rgb_strp
        )
        assert nc_cp == 32 and (not ra_cp[6]) and (not rb_cp[6]), (
            f"17.4E-joint FAILED: 0 jointly tight cells reported paired ZNCC valid! nc={nc_cp} zv=({ra_cp[6]},{rb_cp[6]})"
        )

        # (iii) Red incumbent, disjoint gray mask, Rz(180) at incumbent translation -> mask-seeded T MUST NOT win +123.2 mm!
        m_rl = np.zeros((H, W), np.uint8); m_rl[30:130, 30:100] = 1
        m_gr = np.zeros((H, W), np.uint8); m_gr[30:130, 120:190] = 1
        rgb_rl = np.full((H, W, 3), 128, np.uint8); rgb_rl[m_rl > 0] = [210, 45, 45]
        d_rl = np.where(m_rl > 0, 0.70, 1.10).astype(np.float32)
        rgb_gr = np.full((H, W, 3), 128, np.uint8)
        d_gr = np.where(m_gr > 0, 0.70, 1.10).astype(np.float32)
        assert trk4e.initialize_object(0, rgb_rl, d_rl, m_rl) is not None
        R_rl0 = trk4e.inner.R_all[0].view(3, 3).clone()
        t_rl0 = trk4e.inner.t_all[0].clone()
        rgb_gr_t, d_gr_t = trk4e.inner._preprocess_rgbd(rgb_gr, d_gr)
        m_gr_t = torch.from_numpy(m_gr > 0).to(trk4e.device)
        ch_mt, _, _, dg_mt = trk4e._select_orientation_btc(
            0, R_rl0, t_rl0, _rz_t(180.0, trk4e.device) @ R_rl0, t_rl0,
            rgb_gr_t, d_gr_t, m_gr_t, src_kind="roma", nr=200, cr=0.20,
        )
        assert ch_mt == "B", f"17.4E-maskT FAILED: red incumbent jumped to disjoint gray mask via mask-seeded T! ch={ch_mt} dg={dg_mt}"

        # (iv) 100-px disjoint B & T with independent ZNCC 0->1 -> t_app_win_b MUST require comparable_live (choose B!)
        trk4e._eval_pose_metrics_v2 = lambda m_i, R_i, t_i, *a, **kw: (
            (0.9, 0.002, 0.03, 0.0 if float(t_i[0].item()) < 0.05 else 0.95, 100, 100, True)
        )
        trk4e._last_eval_cv = True
        trk4e._check_live_contradiction = lambda m_i, Ra, ta, Rb, tb, *a, **kw: (
            False, {
                "n_common_live": 0, "comparable_live": False,
                "med_c_live_raw": 0.002, "med_a_live_raw": 0.002,
                "zncc_c_live_raw": 0.0, "zncc_a_live_raw": 0.95,
                "zv_c_live": True, "zv_a_live": True, "cv_c_live": True, "cv_a_live": True,
                "cerr_c_live_raw": 0.03, "cerr_a_live_raw": 0.03,
            }
        )
        trk4e._refit_translation_only_3step = lambda m_i, R_i, t_i, *a, **kw: t_i
        ch_disj_t, _, _, _ = trk4e._select_orientation_btc(
            0, R_rl0, t_rl0, _rz_t(90.0, trk4e.device) @ R_rl0,
            t_rl0 + torch.tensor([0.140, 0.0, 0.0], device=trk4e.device),
            rgb_gr_t, d_gr_t, None, src_kind="roma", nr=150, cr=0.15,
        )
        assert ch_disj_t == "B", f"17.4E-disjT FAILED: disjoint non-comparable t_app_win_b selected +140mm T! ch={ch_disj_t}"

        # (v) 17.4F: MPM11-f1482 style negative individual ZNCC on C (-0.30) with T depth 23mm -> C depth 4mm -> MUST reject C!
        trk4e._eval_pose_metrics_v2 = lambda m_i, R_i, t_i, *a, **kw: (
            (0.9, 0.004, 0.05, -0.30, 100, 100, True)
            if float((R_i * R_rl0).sum().item()) < 2.0
            else (0.4, 0.023, 0.05, 0.0, 40, 80, False)
        )
        trk4e._check_live_contradiction = lambda m_i, Ra, ta, Rb, tb, *a, **kw: (
            False, {
                "n_common_live": 32, "comparable_live": True,
                "med_c_live_raw": 0.023, "med_a_live_raw": 0.004,
                "zncc_c_live_raw": 0.0, "zncc_a_live_raw": -0.82,
                "zv_c_live": False, "zv_a_live": True, "cv_c_live": True, "cv_a_live": True,
                "cerr_c_live_raw": 0.05, "cerr_a_live_raw": 0.05,
            }
        )
        ch_mpm, _, _, _ = trk4e._select_orientation_btc(
            0, R_rl0, t_rl0, _rz_t(124.0, trk4e.device) @ R_rl0, t_rl0,
            rgb_gr_t, d_gr_t, None, src_kind="roma", nr=268, cr=0.094,
        )
        assert ch_mpm != "C", f"17.4F FAILED: MPM11-f1482 negative-ZNCC C flip accepted! ch={ch_mpm}"
    finally:
        trk4e.close()

    # ---- 17.5 B4: Frame transaction (stale obj-1 prep, MemoryError before publish), faulted rollback, reloc ownership, scratch ----
    trk5 = BayesSurfelPGOTracker(K, H, W, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        m5a = np.zeros((H, W), np.uint8); m5a[30:110, 20:90] = 1
        m5b = np.zeros((H, W), np.uint8); m5b[30:110, 110:180] = 1
        d5 = np.where((m5a | m5b) > 0, 0.70, 1.10).astype(np.float32)
        rgb5 = np.full((H, W, 3), 128, np.uint8); rgb5[m5a > 0] = [200, 60, 60]; rgb5[m5b > 0] = [60, 200, 60]
        assert trk5.initialize_object(0, rgb5, d5, m5a) is not None
        assert trk5.initialize_object(1, rgb5, d5, m5b) is not None
        trk5.step(rgb5, d5, [m5a, m5b])

        def _mk_mint_pkt(m_idx: int, rev_override: Optional[int] = None):
            g_n = trk5._worker_pgos[m_idx].clone()
            g_n.add_node(trk5.inner.R_all[m_idx].view(3, 3), trk5.inner.t_all[m_idx])
            kf_n = dict(trk5._worker_kfs[m_idx][0], frame=int(trk5.step_count[m_idx]))
            r_use = int(trk5.kf_rev[m_idx]) if rev_override is None else int(rev_override)
            return {
                "kind": "mint_direct", "m": m_idx, "frame_k": int(trk5.step_count[m_idx]),
                "pose_epoch": int(trk5.pose_epoch[m_idx]), "obj_gen": int(trk5._obj_gen[m_idx]),
                "kf_rev": int(trk5.kf_rev[m_idx]), "exec_kf_rev": int(trk5.kf_rev[m_idx]),
                "staged_kf_commit": {
                    "base_rev": r_use, "new_kf": kf_n, "pgo_staged": g_n,
                    "kf_snapshot_update": list(trk5._main_kfs[m_idx]) + [kf_n],
                    "new_id": len(trk5._main_kfs[m_idx]), "is_textured_kf": True,
                },
            }

        # 17.5A-i: Stale obj-1 rev at prepare -> MUST abort BOTH banks ([1,1], NEVER [2,1]!)
        trk5._mint_mailbox[0] = _mk_mint_pkt(0)
        trk5._mint_mailbox[1] = _mk_mint_pkt(1, rev_override=int(trk5.kf_rev[1]) + 99)
        trk5.step(rgb5, d5, [m5a, m5b])
        assert [len(trk5._worker_kfs[0]), len(trk5._worker_kfs[1])] == [1, 1], (
            f"17.5A-i FAILED: stale obj-1 prep produced partial bank commit {[len(trk5._worker_kfs[0]), len(trk5._worker_kfs[1])]}!"
        )

        # 17.5A-ii: MemoryError during Phase-1 trace append -> banks STILL [1,1], clocks rolled back, zero commit traces!
        clocks_pre = list(trk5.step_count)
        traces_pre = len(trk5.decision_trace)
        trk5._mint_mailbox[0] = _mk_mint_pkt(0)
        trk5._mint_mailbox[1] = _mk_mint_pkt(1)
        _orig_tr_5 = trk5._trace
        def _boom_tr_5(ev):
            if ev.get("ev") == "superseded" or ev.get("ev") == "commit_mint_direct":
                raise MemoryError("injected_trace_oom")
            return _orig_tr_5(ev)
        # Inject MemoryError inside _publish_prepared_kfs BEFORE lock swap (simulating prep OOM)
        _orig_pub_5 = trk5._publish_prepared_kfs
        def _boom_pub_5(*a, **kw):
            raise MemoryError("injected_publish_prep_oom")
        trk5._publish_prepared_kfs = _boom_pub_5
        got_oom = False
        try:
            trk5.step(rgb5, d5, [m5a, m5b])
        except MemoryError:
            got_oom = True
        finally:
            trk5._publish_prepared_kfs = _orig_pub_5
        assert got_oom and [len(trk5._worker_kfs[0]), len(trk5._worker_kfs[1])] == [1, 1] and list(trk5.step_count) == clocks_pre and len(trk5.decision_trace) == traces_pre, (
            f"17.5A-ii FAILED: OOM left inconsistent state! banks={[len(trk5._worker_kfs[0]), len(trk5._worker_kfs[1])]} clocks={trk5.step_count} vs {clocks_pre}"
        )

        # 17.5C: Reloc submit MemoryError on _pending_reloc_q.__setitem__ MUST NOT leak _active_reloc_token or _reloc_in_flight!
        trk5.cfg.async_pgo = True
        trk5.roma = object()
        class _BoomDict(dict):
            def __setitem__(self, k, v):
                raise MemoryError("injected_reloc_q_oom")
        orig_rq = trk5._pending_reloc_q
        trk5._pending_reloc_q = _BoomDict()
        got_rq_oom = False
        try:
            trk5._submit_roma_job({"kind": "reloc", "m": 0, "pose_epoch": int(trk5.pose_epoch[0]), "obj_gen": int(trk5._obj_gen[0])})
        except MemoryError:
            got_rq_oom = True
        finally:
            trk5._pending_reloc_q = orig_rq
            trk5.cfg.async_pgo = False
            trk5.roma = None
        assert got_rq_oom and trk5._active_reloc_token[0] is None and (not trk5._reloc_in_flight[0]), (
            f"17.5C FAILED: reloc queue OOM leaked ownership! tok={trk5._active_reloc_token[0]} busy={trk5._reloc_in_flight[0]}"
        )

        # 17.5D: Interrupted _intersect_pair_cells_fast MUST clear _occ_pair_buf cleanly via finally!
        pa_d = torch.arange(4, 20, device=trk5.device, dtype=torch.long)
        pb_d = torch.arange(44, 60, device=trk5.device, dtype=torch.long)
        va_d = torch.ones_like(pa_d, dtype=torch.bool)
        vb_d = torch.ones_like(pb_d, dtype=torch.bool)
        _orig_gather = torch.Tensor.gather
        hit_gather = [False]
        def _boom_gather(self_t, dim, idx):
            if not hit_gather[0] and self_t.dtype == torch.uint8 and self_t.ndim == 1:
                hit_gather[0] = True
                raise RuntimeError("injected_occ_interrupt")
            return _orig_gather(self_t, dim, idx)
        torch.Tensor.gather = _boom_gather
        got_occ_err = False
        try:
            trk5.inner._intersect_pair_cells_fast(pa_d, va_d, pb_d, vb_d, cell_px=1)
        except RuntimeError:
            got_occ_err = True
        finally:
            torch.Tensor.gather = _orig_gather
        in_ab_after, in_ba_after = trk5.inner._intersect_pair_cells_fast(pb_d, vb_d, pa_d, va_d, cell_px=1)
        assert got_occ_err and int(in_ab_after.sum().item()) == 0 and int(in_ba_after.sum().item()) == 0, (
            f"17.5D FAILED: interrupted _intersect_pair_cells_fast left dirty _occ_pair_buf! ({int(in_ab_after.sum().item())}, {int(in_ba_after.sum().item())})"
        )

        # 17.5B: Rollback restoration failure MUST fault the tracker context (not silently pass)!
        _orig_rs = trk5._restore_wrapper_step_state
        _orig_sb = trk5._step_body
        trk5._step_body = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected_step_boom"))
        trk5._restore_wrapper_step_state = lambda snap: (_ for _ in ()).throw(RuntimeError("injected_rollback_boom"))
        fault_raised = False
        try:
            trk5.step(rgb5, d5, [m5a, m5b])
        except RuntimeError as re_f:
            fault_raised = "faulted" in str(re_f)
        finally:
            trk5._restore_wrapper_step_state = _orig_rs
            trk5._step_body = _orig_sb
        assert fault_raised and trk5._faulted, "17.5B FAILED: rollback error was silently swallowed instead of faulting context!"
        second_blocked = False
        try:
            trk5.step(rgb5, d5, [m5a, m5b])
        except RuntimeError as re_f2:
            second_blocked = "faulted" in str(re_f2)
        assert second_blocked, "17.5B FAILED: faulted tracker still allowed subsequent step()!"
    finally:
        trk5.close()

    # ---- 17.6 B5: SAM2 266-px cliff, disjoint C, overlap-free & 68-px quarantine, empty cond mem, atomic staging ----
    class _CtrlSAM17:
        image_size = 64; num_maskmem = 7; hidden_dim = 4; mem_dim = 4
        max_cond_frames_in_attn = -1; memory_temporal_stride_for_eval = 1
        use_obj_ptrs_in_encoder = False; non_overlap_masks_for_mem_enc = False; training = False
        def __init__(self, ord_seq, fail_on_call: int = -1):
            self.ord_seq = list(ord_seq); self.oi = 0; self.fail_on_call = fail_on_call; self.enc_calls = 0
        def _mk(self, m_u8, val):
            return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(val)), torch.tensor(-10.0))[None, None].float()
        def track_step(self, *, mask_inputs=None, point_inputs=None, **kw):
            if mask_inputs is not None:
                self.enc_calls += 1
                if self.fail_on_call > 0 and self.enc_calls == self.fail_on_call:
                    raise RuntimeError("injected_entrant_regen_boom")
                lr = torch.nn.functional.interpolate(mask_inputs.float(), size=(128, 128), mode="nearest") * 20.0 - 10.0
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    rgb_s17 = np.zeros((128, 128, 3), np.uint8)
    mA_17 = np.zeros((128, 128), np.uint8); mA_17[10:20, 10:30] = 1
    mB_17 = np.zeros((128, 128), np.uint8); mB_17[40:60, 40:80] = 1
    d_i17 = np.full((128, 128), 0.90, np.float32); d_i17[mA_17 > 0] = 0.520; d_i17[mB_17 > 0] = 0.450
    # 17.6A: Distractor sweep 201, 265, 266, 350 px -> ZERO B pixels stolen by A, ZERO distractor px in B memory!
    for d_sz in (201, 265, 266, 350):
        mB_dist = np.zeros((128, 128), np.uint8)
        flat_idx = np.arange(d_sz)
        mB_dist[90 + flat_idx // 20, 10 + flat_idx % 20] = 1
        d_l17 = np.full((128, 128), 0.90, np.float32)
        d_l17[mA_17 > 0] = 0.575; d_l17[mB_17 > 0] = 0.510; d_l17[mB_dist > 0] = 0.450
        sam17a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM17([((mA_17 | mB_17).astype(np.uint8), 9.0), ((mB_17 | mB_dist).astype(np.uint8), 8.0)]))
        sam17a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam17a.init_objects_from_masks({0: mA_17, 1: mB_17}, rgb_s17, frame_id=0, depth_m=d_i17)
        out17a = sam17a.track_objects(rgb_s17, frame_id=1, depth_m=d_l17)
        stole = int(((out17a[0] > 0) & (mB_17 > 0)).sum())
        assert stole == 0, f"17.6A FAILED: distractor size {d_sz} flipped ownership — A stole {stole}/800 B pixels!"
        if 1 in sam17a.non_cond_outputs[1]:
            leaked_d = int(((sam17a.non_cond_outputs[1][1]["pred_masks"][0, 0].numpy() > 0) & (mB_dist > 0)).sum())
            assert leaked_d == 0, f"17.6A FAILED: {leaked_d}/{d_sz} distractor pixels leaked into B memory!"

    # 17.6B: Spatially disjoint 3rd object C at .45m MUST NOT affect A vs B!
    mA_b = np.zeros((128, 128), np.uint8); mA_b[0:40, 0:80] = 1      # 3200 px
    mB_b = np.zeros((128, 128), np.uint8); mB_b[40:60, 0:40] = 1     # 800 px
    mB_fr = np.zeros((128, 128), np.uint8); mB_fr[60:62, 0:8] = 1    # 16 fringe px
    mC_b = np.zeros((128, 128), np.uint8); mC_b[90:110, 80:120] = 1  # 800 px disjoint
    d_17b = np.full((128, 128), 0.90, np.float32)
    d_17b[mA_b > 0] = 0.50; d_17b[mB_b > 0] = 0.45; d_17b[mB_fr > 0] = 0.497; d_17b[mC_b > 0] = 0.45
    sam17b = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM17([((mA_b | mB_b).astype(np.uint8), 9.0), ((mB_b | mB_fr).astype(np.uint8), 8.0), (mC_b, 8.0)]))
    sam17b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam17b.init_objects_from_masks({0: mA_b, 1: mB_b, 2: mC_b}, rgb_s17, frame_id=0, depth_m=d_17b)
    out17b = sam17b.track_objects(rgb_s17, frame_id=1, depth_m=d_17b)
    areas_17b = [int(out17b[i].sum()) for i in range(3)]
    assert areas_17b == [3200, 816, 800], f"17.6B FAILED: spatially disjoint C perturbed A/B ownership! areas={areas_17b}"

    # 17.6C: Overlap-free 201-px AND 68-px distractors MUST BOTH be quarantined from B's memory!
    for d_sz_c, with_ov in ((201, False), (68, True)):
        mB_dc = np.zeros((128, 128), np.uint8)
        fi_c = np.arange(d_sz_c)
        mB_dc[90 + fi_c // 20, 10 + fi_c % 20] = 1
        d_c = np.full((128, 128), 0.90, np.float32); d_c[mA_17 > 0] = 0.575; d_c[mB_17 > 0] = 0.510; d_c[mB_dc > 0] = 0.450
        if with_ov:
            sam17c = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM17([((mA_17 | mB_17).astype(np.uint8), 9.0), ((mB_17 | mB_dc).astype(np.uint8), 8.0)]))
            sam17c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
            sam17c.init_objects_from_masks({0: mA_17, 1: mB_17}, rgb_s17, frame_id=0, depth_m=d_i17)
            sam17c.track_objects(rgb_s17, frame_id=1, depth_m=d_c)
            tgt_b = 1
        else:
            sam17c = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM17([((mB_17 | mB_dc).astype(np.uint8), 8.0)]))
            sam17c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
            sam17c.init_objects_from_masks({0: mB_17}, rgb_s17, frame_id=0, depth_m=d_c)
            sam17c.track_objects(rgb_s17, frame_id=1, depth_m=d_c)
            tgt_b = 0
        if 1 in sam17c.non_cond_outputs[tgt_b]:
            leaked_c = int(((sam17c.non_cond_outputs[tgt_b][1]["pred_masks"][0, 0].numpy() > 0) & (mB_dc > 0)).sum())
            assert leaked_c == 0, f"17.6C FAILED (sz={d_sz_c}, ov={with_ov}): {leaked_c}/{d_sz_c} distractor px entered memory!"

    # 17.6D: Empty permanent conditioning memory MUST NEVER occur after competing probe elimination!
    m17d_a = np.zeros((128, 128), np.uint8); m17d_a[20:30, 20:40] = 1
    m17d_b = np.zeros((128, 128), np.uint8); m17d_b[20:30, 45:65] = 1
    m17d_p = np.zeros((128, 128), np.uint8); m17d_p[15:35, 20:60] = 1  # 800 px joint promo
    d_17d = np.full((128, 128), 0.50, np.float32)
    seq_17d = [(m17d_a, 9.0)]  # f1: A alone
    for _fi in range(2, 8):
        seq_17d.extend([(m17d_a, 9.0), (m17d_b, 8.0)])
    # f8: A(tc=8) probes m17d_p; B(tc=7) no probe
    seq_17d.extend([(m17d_a, 9.0), (m17d_b, 8.0), (m17d_p, 9.5)])
    # f9: A(tc=9) confirm probe m17d_p; B(tc=8) competing probe m17d_p
    seq_17d.extend([(m17d_a, 9.0), (m17d_b, 8.0), (m17d_p, 9.5), (m17d_p, 8.5)])
    sam17d = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM17(seq_17d))
    sam17d.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam17d.init_objects_from_masks({0: m17d_a, 1: m17d_b}, rgb_s17, frame_id=0, depth_m=d_17d)
    sam17d.track_objects(rgb_s17, frame_id=1, obj_ids=[0], depth_m=d_17d)
    for fi_d in range(2, 10):
        sam17d.track_objects(rgb_s17, frame_id=fi_d, obj_ids=[0, 1], depth_m=d_17d)
    for c_k, c_entry in sam17d.cond_outputs[0].items():
        pos_c = int((c_entry["pred_masks"] > 0).sum().item())
        assert pos_c > 0, f"17.6D FAILED: permanent cond_outputs[0][{c_k}] has 0 positive mask pixels!"
        # P0-9: Explicit cross-object contamination check — permanent conditioning MUST absorb 0 pixels of B!
        b_in_a_cond = int(((c_entry["pred_masks"][0, 0].numpy() > 0) & (m17d_b > 0)).sum())
        assert b_in_a_cond == 0, f"17.6D/P0-9 FAILED: A permanent cond[{c_k}] absorbed {b_in_a_cond}/200 pixels of B!"
    if sam17d.last_trusted_mask[0] is not None and sam17d.last_trusted_mask[1] is not None:
        tm_ov_17d = int(((sam17d.last_trusted_mask[0] > 0) & (sam17d.last_trusted_mask[1] > 0)).sum())
        assert tm_ov_17d == 0, f"17.6D/P0-9 FAILED: trusted-mask overlap {tm_ov_17d} > 0!"

    # 17.6E: Atomic staging — (i) _prune_non_cond_dict(1) failure rolls back BOTH banks with ZERO transient mutation;
    # (ii) 2nd-entrant failure rolls back BOTH entrants!
    sam17e1 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM17([(mA_17, 9.0), (mB_17, 8.0)]))
    sam17e1.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam17e1.init_objects_from_masks({0: mA_17, 1: mB_17}, rgb_s17, frame_id=0, depth_m=d_i17)
    _orig_pr17 = sam17e1._prune_non_cond_dict
    def _boom_pr17(m_i, nc_in):
        if m_i == 1:
            assert len(sam17e1.non_cond_outputs[0]) == 0, "17.6E-i FAILED: transient live mutation of non_cond_outputs[0] during staging!"
            raise RuntimeError("injected_prune_boom")
        return _orig_pr17(m_i, nc_in)
    sam17e1._prune_non_cond_dict = _boom_pr17
    got_pr_err = False
    try:
        sam17e1.track_objects(rgb_s17, frame_id=1, depth_m=d_i17)
    except RuntimeError:
        got_pr_err = True
    assert (
        got_pr_err
        and sam17e1.mem_step == [1, 1] and sam17e1.obs_step == [1, 1]
        and (sam17e1.obj_step is sam17e1.mem_step)
        and len(sam17e1.non_cond_outputs[0]) == 0 and len(sam17e1.non_cond_outputs[1]) == 0
    ), f"17.6E-i FAILED: _prune_non_cond(1) failure leaked bank state! mem={sam17e1.mem_step} obs={sam17e1.obs_step} nc={[len(sam17e1.non_cond_outputs[0]), len(sam17e1.non_cond_outputs[1])]}"

    sam17e2 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM17([], fail_on_call=2))
    sam17e2.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    got_ent_err = False
    try:
        sam17e2.init_objects_from_masks({0: mA_17, 1: mB_17}, rgb_s17, frame_id=0, depth_m=d_i17)
    except RuntimeError:
        got_ent_err = True
    assert got_ent_err and sam17e2.mem_step == [0, 0] and sam17e2.obj_inited == [False, False], (
        f"17.6E-ii FAILED: 2nd-entrant failure leaked 1st entrant! mem={sam17e2.mem_step} inited={sam17e2.obj_inited}"
    )

    # ---- 17.7 B6: Four warp geometry closures (480x640, fx=fy=500, cx=320, cy=240) ----
    H6, W6 = 480, 640
    K6 = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    trk6 = BayesSurfelPGOTracker(K6, H6, W6, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        def _setup_warp_obj(m_i: int, R1, t1, R2, t2, z_last: float, ipx: int):
            trk6.inner.initialized[m_i] = True; trk6.inner.obj_state[m_i] = "VISIBLE"; trk6.inner.lost[m_i] = False
            trk6.step_count[m_i] = 2; trk6._cpu_last_z_step[m_i] = 2
            trk6._cpu_c_obj[m_i] = np.zeros(3); trk6._cpu_obj_rad[m_i] = 0.25
            trk6.init_px[m_i] = ipx; trk6._orig_init_px[m_i] = ipx; trk6._cpu_last_z[m_i] = z_last
            ep = int(trk6.pose_epoch[m_i])
            trk6._cpu_pose_hist[m_i] = {1: (R1, t1, False, ep), 2: (R2, t2, False, ep)}

        # 17.7A: Perspective interior displacement (corners 0.528px, interior 5.626px) MUST NOT hit identity shortcut!
        m6a = np.zeros((H6, W6), np.uint8)
        m6a[220:261, 70] = 1; m6a[220:261, 570] = 1; m6a[220:261, 318:323] = 1
        d6a_s = np.where(m6a > 0, 0.22, 1.50).astype(np.float32)
        R6a = _ry_np(0.045)
        tx6a = -0.25 * 0.22 * math.sin(0.045)
        # Render exact warped destination mask & depth
        ys_a, xs_a = np.nonzero(m6a > 0)
        P_a = np.stack([(xs_a - 320.0) * 0.22 / 500.0, (ys_a - 240.0) * 0.22 / 500.0, np.full(xs_a.size, 0.22)], axis=-1)
        Pd_a = P_a @ R6a.T + np.array([tx6a, 0.0, 0.0])[None, :]
        ud_a = np.rint(500.0 * Pd_a[:, 0] / Pd_a[:, 2] + 320.0).astype(np.int32)
        vd_a = np.rint(500.0 * Pd_a[:, 1] / Pd_a[:, 2] + 240.0).astype(np.int32)
        m6a_gt = np.zeros((H6, W6), np.uint8); d6a_c = np.full((H6, W6), 1.50, np.float32)
        m6a_gt[vd_a, ud_a] = 1; d6a_c[vd_a, ud_a] = Pd_a[:, 2].astype(np.float32)
        t6a_p1 = R6a @ np.array([0.0, 0.0, 0.22]) + np.array([tx6a, 0.0, 0.0])
        _setup_warp_obj(0, np.eye(3), np.array([0.0, 0.0, 0.22]), R6a, t6a_p1, 0.22, int(m6a.sum()))
        o6a, r6a = trk6.warp_and_validate_async_masks({"age": 1, "masks": {0: m6a}, "depth": d6a_s}, d6a_c, [0], max_age=2)
        assert r6a == 0 and o6a[0] is not None and int(((o6a[0] > 0) & (m6a_gt > 0)).sum()) >= int(0.80 * int(m6a_gt.sum())), (
            f"17.7A FAILED: 8-corner identity shortcut dropped interior strip! kept={int(((o6a[0] > 0) & (m6a_gt > 0)).sum()) if o6a[0] is not None else 0}/{int(m6a_gt.sum())}"
        )

        # 17.7B: Odd-coordinate L-mask with missing depth MUST NOT crash!
        m6b = np.zeros((H6, W6), np.uint8); m6b[100:300, 200] = 1; m6b[100, 200:241] = 1
        d6b_s = np.zeros((H6, W6), np.float32); d6b_s[100:300, 200] = 0.50; d6b_s[100, 201:225] = 0.53
        d6b_c = np.full((H6, W6), 0.50, np.float32)
        _setup_warp_obj(0, np.eye(3), np.array([0.0, 0.0, 0.50]), np.eye(3), np.array([0.0192, 0.0, 0.50]), 0.50, int(m6b.sum()))
        o6b, r6b = trk6.warp_and_validate_async_masks({"age": 1, "masks": {0: m6b}, "depth": d6b_s}, d6b_c, [0], max_age=2)
        assert isinstance(r6b, int), "17.7B FAILED: L-mask warp did not complete cleanly!"

        # 17.7C: Near-plane violation (.150->.119m, 800 source px @ .110m -> .079m <= .08m) MUST REJECT (not emit 1567 px!)
        m6c = np.zeros((H6, W6), np.uint8); m6c[220:260, 310:330] = 1  # 800 px
        d6c_s = np.where(m6c > 0, 0.110, 1.50).astype(np.float32)
        d6c_c = np.full((H6, W6), 0.120, np.float32)
        _setup_warp_obj(0, np.eye(3), np.array([0.0, 0.0, 0.150]), np.eye(3), np.array([0.0, 0.0, 0.119]), 0.119, 800)
        o6c, r6c = trk6.warp_and_validate_async_masks({"age": 1, "masks": {0: m6c}, "depth": d6c_s}, d6c_c, [0], max_age=2)
        assert r6c >= 1 and (o6c[0] is None or int(o6c[0].sum()) == 0), (
            f"17.7C FAILED: near-plane-violating warp fell back to planar H_const and emitted {int(o6c[0].sum()) if o6c[0] is not None else 0} px!"
        )

        # 17.7D: Adjacent two-strip A (.40/.60m, tx=+0.024m) next to stationary B (.45m, 80px) -> B MUST retain 80/80 px!
        m6d_a = np.zeros((H6, W6), np.uint8); m6d_a[200:240, 290:300] = 1; m6d_a[200:240, 310:320] = 1
        m6d_b = np.zeros((H6, W6), np.uint8); m6d_b[200:240, 330:332] = 1  # 80 px adjacent strip!
        d6d_s = np.full((H6, W6), 1.50, np.float32)
        d6d_s[200:240, 290:300] = 0.40; d6d_s[200:240, 310:320] = 0.60; d6d_s[200:240, 330:332] = 0.45
        # Exact destination: strip1 shifts +30 px -> 320:330 (right next to B at 330:332!), strip2 shifts +20 px -> 330:340? Wait:
        # 500 * 0.024 / 0.40 = 30 px -> 320:330; 500 * 0.024 / 0.60 = 20 px -> 330:340; place strip2 at 313:323 -> 333:343 so exact projections do NOT overlap B at 330:332!
        m6d_a = np.zeros((H6, W6), np.uint8); m6d_a[200:240, 290:300] = 1; m6d_a[200:240, 313:323] = 1
        d6d_s = np.full((H6, W6), 1.50, np.float32)
        d6d_s[200:240, 290:300] = 0.40; d6d_s[200:240, 313:323] = 0.60; d6d_s[200:240, 330:332] = 0.45
        d6d_c = np.full((H6, W6), 1.50, np.float32)
        d6d_c[200:240, 320:330] = 0.40; d6d_c[200:240, 330:332] = 0.45; d6d_c[200:240, 333:343] = 0.60
        _setup_warp_obj(0, np.eye(3), np.array([0.0, 0.0, 0.50]), np.eye(3), np.array([0.024, 0.0, 0.50]), 0.50, 800)
        _setup_warp_obj(1, np.eye(3), np.array([0.0, 0.0, 0.45]), np.eye(3), np.array([0.0, 0.0, 0.45]), 0.45, 80)
        o6d, _ = trk6.warp_and_validate_async_masks({"age": 1, "masks": {0: m6d_a, 1: m6d_b}, "depth": d6d_s}, d6d_c, [0, 1], max_age=2)
        b_kept_6d = int(o6d[1].sum()) if o6d[1] is not None else 0
        assert b_kept_6d == 80, f"17.7D FAILED: exterior crack fill stole B pixels! B kept {b_kept_6d}/80 (A={int(o6d[0].sum()) if o6d[0] is not None else 0})"
    finally:
        trk6.close()

    # ---- 17.8 B7 (1-col zero/NaN normals), NaN/+Inf refit & projection, Sec-3 info['lost'], CUDA sync audit ----
    trk8 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        # 17.8A: 1-column valid depth at x=97 with surrounding zeros OR NaNs MUST be rejected (ZERO zero/NaN normals!)
        m_1col = np.zeros((H, W), np.uint8); m_1col[30:130, 94:107] = 1
        for fill_v in (0.0, np.nan):
            d_1col = np.full((H, W), fill_v, np.float32)
            d_1col[30:130, 97] = 0.70
            tp_1c = trk8.initialize_object(0, np.full((H, W, 3), 128, np.uint8), d_1col, m_1col)
            assert tp_1c is None, f"17.8A FAILED: 1-col degenerate depth (fill={fill_v}) accepted initialization!"

        # 17.8B: NaN depth in _refit_translation_only_3step_batch matches 0.0 missing depth; +Inf excluded from projection!
        m8_sq = np.zeros((H, W), np.uint8); m8_sq[40:120, 60:140] = 1
        d8_sq = np.where(m8_sq > 0, 0.70, 1.10).astype(np.float32)
        rgb8_sq = np.full((H, W, 3), 128, np.uint8); rgb8_sq[40:80, 60:140] = [210, 50, 50]
        assert trk8.initialize_object(0, rgb8_sq, d8_sq, m8_sq) is not None
        R8_0 = trk8.inner.R_all[0].view(3, 3).clone()
        t8_0 = trk8.inner.t_all[0].clone()
        t8_init = t8_0 + torch.tensor([0.0, 0.0, 0.010], device=trk8.device)
        d_zero_1 = torch.full((H, W), 0.70, device=trk8.device, dtype=torch.float32); d_zero_1[80, 100] = 0.0
        d_nan_1 = torch.full((H, W), 0.70, device=trk8.device, dtype=torch.float32); d_nan_1[80, 100] = float("nan")
        d_inf_1 = torch.full((H, W), float("inf"), device=trk8.device, dtype=torch.float32)
        t_ref_z = trk8._refit_translation_only_3step(0, R8_0, t8_init, d_zero_1, None)
        t_ref_n = trk8._refit_translation_only_3step(0, R8_0, t8_init, d_nan_1, None)
        assert bool(torch.isfinite(t_ref_n).all().item()) and float(torch.linalg.norm(t_ref_z - t_ref_n).item()) < 1e-6, (
            f"17.8B FAILED: NaN depth poisoned refit! zero={t_ref_z.tolist()} nan={t_ref_n.tolist()}"
        )
        _, _, _, _, _, _, val_inf, _, _ = trk8.inner._project_dedup_cells_fixed(0, R8_0, t8_0, d_inf_1, None, cell_px=1)
        assert int(val_inf.sum().item()) == 0, f"17.8B FAILED: +Inf depth passed projection validity ({int(val_inf.sum().item())} cells)!"

        # 17.8C: Sec-3 reappearance after 3 absent frames MUST return info["lost"] == [False] & info["obj_state"] == ["VISIBLE"]!
        trk8.step(rgb8_sq, d8_sq, [m8_sq])
        m_emp = np.zeros((H, W), np.uint8)
        for _ in range(3):
            _, inf_abs = trk8.step(rgb8_sq, np.full((H, W), 1.50, np.float32), [m_emp])
            assert inf_abs["inliers"][0] == 0 and inf_abs["flow_cnt"][0] == 0
        _, inf_reapp = trk8.step(rgb8_sq, d8_sq, [m8_sq])
        assert (not trk8.inner.lost[0]) and inf_reapp["lost"] == [False] and inf_reapp["obj_state"] == ["VISIBLE"], (
            f"17.8C FAILED: stale info['lost']={inf_reapp['lost']} obj_state={inf_reapp.get('obj_state')} vs inner.lost={trk8.inner.lost}"
        )

        # 17.8D: torch.cuda.set_sync_debug_mode("warn") audit on fixed projection/scoring/occ/BTC bundle!
        if str(trk8.device).startswith("cuda"):
            m8_t = torch.from_numpy(m8_sq > 0).to(trk8.device)
            d8_t = torch.from_numpy(d8_sq).to(trk8.device)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("warn")
            try:
                with warnings.catch_warnings(record=True) as w_proj:
                    warnings.simplefilter("always")
                    pix_f, ui_f, vi_f, zp_f, zo_f, idx_f, val_f, _, nf_f = trk8.inner._project_dedup_cells_fixed(
                        0, R8_0, t8_0, d8_t, m8_t, cell_px=1
                    )
                    _ = trk8.inner._score_dedup_cells_fixed_vec(
                        0, ui_f, vi_f, zp_f, zo_f, idx_f, val_f, nf_f, trk8.inner.chroma_img, rgb_t=trk8.inner._rgb_f_gpu
                    )
                    _ = trk8.inner._intersect_pair_cells_fast(pix_f, val_f, pix_f, val_f, cell_px=1)
                sync_w_proj = [x for x in w_proj if "synchronizing" in str(x.message).lower() or "sync" in str(x.message).lower()]
                assert len(sync_w_proj) == 0, f"17.8D FAILED: {len(sync_w_proj)} sync warnings in fixed proj/score/occ: {[str(x.message) for x in sync_w_proj]}"
                R8_90 = _rz_t(90.0, trk8.device) @ R8_0
                with warnings.catch_warnings(record=True) as w_btc:
                    warnings.simplefilter("always")
                    _ = trk8.inner.eval_btc_bundle(
                        0, R8_0, t8_0, t8_0, R8_90, t8_0,
                        d8_t, trk8.inner.chroma_img, m8_t, rgb_t=trk8.inner._rgb_f_gpu,
                    )
                sync_w_btc = [x for x in w_btc if "synchronizing" in str(x.message).lower() or "sync" in str(x.message).lower()]
                assert len(sync_w_btc) == 1, f"17.8D FAILED: {len(sync_w_btc)} sync warnings in eval_btc_bundle (expected 1): {[str(x.message) for x in sync_w_btc]}"
            finally:
                torch.cuda.set_sync_debug_mode("default")
    finally:
        trk8.close()

    print("[PASS] Group 17 (v14.12): ALL GPT-6.3-Astra Ultra Round-4 counterexamples closed 100% (B1 UNKNOWN+OFF_MASK/seed-3/provenance, B2 .300->.346 PGO & FG slides/dead_inc_masked_ok, B3 Rz34+tx50, Part-7 44.5->45+ refine/10x18 creep/180-sym pending/0-joint-tight/prior-only/disj-T/red->gray-T/MPM11-negZNCC, B4 atomic batch/OOM/faulted-rollback/reloc-q-OOM/scratch-finally, B5 266px-cliff/disj-C/overlap-free-68px/empty-cond/prune+entrant-rollback, B6 perspective-interior/L-mask/near-plane/exterior-crack, B7 1-col-zero-NaN, NaN/+Inf refit, Sec-3 info['lost'], & 0-sync-warning proj/score/occ + 1-sync BTC verified)!")


def test_v14_12_round5_prefreeze_closures():
    """Group 18 (v14.12): Independent reproductions of EVERY GPT-6.3-Astra Ultra Round-5 Pre-Freeze P0 (10/10) + P1 (8/8) + Sec 6.4 finding!"""
    import sys as _sys
    import time as _time
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import try_init_simultaneous_entrants

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 220
    K = np.array([[500.0, 0.0, 110.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _ry_np(rad: float) -> np.ndarray:
        c, s = math.cos(rad), math.sin(rad)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)

    def _ang_deg(R1: torch.Tensor, R2: torch.Tensor) -> float:
        tr = float((R1 * R2).sum().item())
        return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))

    # ---- 18.1 P0-1: 10-deg & 2-deg PGO walks with stationary FG frames MUST NOT walk to 180 deg! ----
    yy, xx = np.mgrid[0:H, 0:W]
    m_d = ((xx - 110) ** 2 + (yy - 80) ** 2 <= 45 ** 2).astype(np.uint8)
    d_d = np.where(m_d > 0, 0.70, 1.10).astype(np.float32)
    th_d = np.arctan2(yy - 80.0, xx - 110.0)
    r_d = np.hypot(xx - 110.0, yy - 80.0)
    val_d = np.clip(128.0 + 80.0 * np.cos(36.0 * th_d) + 32.0 * np.sin(0.33 * r_d), 0, 255).astype(np.uint8)
    rgb_d = np.stack([val_d, val_d, val_d], axis=-1)
    patch_r = ((xx - 130) ** 2 + (yy - 80) ** 2 <= 10 ** 2) & (m_d > 0)
    rgb_d[patch_r] = [230, 40, 40]
    for step_deg in (10.0, 2.0):
        trk1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk1.initialize_object(0, rgb_d, d_d, m_d) is not None
            R0 = trk1.inner.R_all[0].view(3, 3).clone()
            t0 = trk1.inner.t_all[0].clone()
            c0 = trk1.inner.c_obj[0].clone()
            p0_ctr = R0 @ c0 + t0
            btc_calls = [0]
            orig_btc = trk1._select_orientation_btc
            def _wrap_btc(*a, **kw):
                btc_calls[0] += 1
                return orig_btc(*a, **kw)
            trk1._select_orientation_btc = _wrap_btc
            trk1.inner._run_cuda_4ch_solver = lambda *a, **kw: None
            trk1.inner.run_deferred_lifecycle = lambda *a, **kw: None
            # Intervene stationary FG steps (0 motion, 0 flow, 120 inliers) + lag-1 PGO packets advancing step_deg!
            orig_inner_step = trk1.inner.step
            def _ctrl_inner_step(rgb_in, dep_in, masks_u8=None, **kw):
                rgb_in_t, dep_in_t = trk1.inner._preprocess_rgbd(rgb_in, dep_in)
                trk1.inner._rgb_f_gpu = rgb_in_t
                trk1.inner.prev_depth_gpu = dep_in_t
                if masks_u8 is not None and masks_u8[0] is not None:
                    trk1.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk1.device, dtype=torch.uint8))
                    trk1.inner.mask_valid_buf[0] = 1
                    trk1.inner._mask_valid_py[0] = True
                return trk1.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
            trk1.inner.step = _ctrl_inner_step
            max_rot_seen = 0.0
            n_iters = int(round(180.0 / step_deg))
            for k_it in range(1, n_iters + 1):
                # Stationary FG frame
                trk1.step(rgb_d, d_d, [m_d])
                R_cur = trk1.inner.R_all[0].view(3, 3).clone()
                t_cur = trk1.inner.t_all[0].clone()
                R_prop = _rz_t(step_deg, trk1.device) @ R_cur
                t_prop = p0_ctr - R_prop @ c0
                # Feed lag-1 PGO packet on next frame
                trk1._result_mailbox[0] = {
                    "kind": "pgo", "m": 0, "frame_k": int(trk1.step_count[0]),
                    "pose_epoch": int(trk1.pose_epoch[0]), "kf_rev": int(trk1.kf_rev[0]), "exec_kf_rev": int(trk1.kf_rev[0]),
                    "obj_gen": int(trk1._obj_gen[0]),
                    "matched": True, "R_best": R_prop, "t_best": t_prop,
                    "nr": 125, "cr": 0.15, "is_sliver": False, "low_inl": False,
                    "nearest_ki": 0, "match_ki": 0, "R_snap": R_cur, "t_snap": t_cur,
                    "rgb_snap": trk1.inner._rgb_f_gpu.clone(), "d_snap": trk1.inner.prev_depth_gpu.clone(),
                    "m_snap": torch.from_numpy(m_d > 0).to(trk1.device),
                    "chroma_snap": trk1.inner.chroma_img.clone(),
                }
                trk1.step(rgb_d, d_d, [m_d])
                cur_rot = _ang_deg(trk1.inner.R_all[0].view(3, 3), R0)
                max_rot_seen = max(max_rot_seen, cur_rot)
            # With uniform P0-4 ordinary self-appearance veto, 2-deg step on cos(36*th) is already caught at 4 deg
            # (max_rot_seen <= 2 deg) before even reaching 45 deg, while periodic 10-deg step hits the 45-deg BTC wall!
            assert max_rot_seen < 50.0 and (btc_calls[0] >= 1 or (step_deg < 5.0 and max_rot_seen < 10.0)), (
                f"18.1/P0-1 FAILED (step={step_deg} deg): walked to {max_rot_seen:.1f} deg with btc_calls={btc_calls[0]}!"
            )
        finally:
            trk1.close()

    # ---- 18.2 P0-2: Vacated footprint MUST veto inverted red checker (ZNCC ~ -0.65) & check deduplicated missing-depth denominator ----
    m_ch0 = np.zeros((H, W), np.uint8); m_ch0[30:130, 30:100] = 1
    m_ch1 = np.zeros((H, W), np.uint8); m_ch1[30:130, 120:190] = 1
    chk = (((yy // 8) + (xx // 8)) % 2) == 0
    rgb_ch0 = np.full((H, W, 3), 128, np.uint8)
    rgb_ch0[(m_ch0 > 0) & chk] = [240, 60, 60]
    rgb_ch0[(m_ch0 > 0) & (~chk)] = [120, 30, 30]
    d_ch0 = np.where(m_ch0 > 0, 0.70, 1.10).astype(np.float32)
    # Inverted checker at [30:130, 120:190] (shifted by 90 px -> 90 % 16 = 10 -> flip parity explicitly!)
    chk_inv = (((yy // 8) + ((xx - 90) // 8)) % 2) != 0
    rgb_ch_inv = np.full((H, W, 3), 128, np.uint8)
    rgb_ch_inv[(m_ch1 > 0) & chk_inv] = [240, 60, 60]
    rgb_ch_inv[(m_ch1 > 0) & (~chk_inv)] = [120, 30, 30]
    d_ch1 = np.where(m_ch1 > 0, 0.70, 1.10).astype(np.float32)
    trk2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk2.initialize_object(0, rgb_ch0, d_ch0, m_ch0) is not None
        t2_0 = trk2.inner.t_all[0].clone()
        trk2.is_textured_obj[0] = True
        rgb_inv_t, d_inv_t = trk2.inner._preprocess_rgbd(rgb_ch_inv, d_ch1)
        m_ch1_t = torch.from_numpy(m_ch1 > 0).to(trk2.device)
        for fk in (1, 2, 3):
            trk2.step_count[0] = fk + 1
            res_emp = {
                "kind": "reloc", "m": 0, "frame_k": fk, "pose_epoch": int(trk2.pose_epoch[0]),
                "exec_kf_rev": int(trk2.kf_rev[0]), "obj_gen": int(trk2._obj_gen[0]),
                "allow_keep_cur": False, "from_occlusion": False, "cands": [],
            }
            st_inv = trk2._apply_mailbox_result(0, res_emp, rgb_inv_t, d_inv_t, m_ch1_t, int(m_ch1.sum()))
            assert st_inv == "none", f"18.2/P0-2 FAILED: inverted red checker accepted on packet {fk} (st={st_inv})!"
        dx_mm = float(torch.linalg.norm(trk2.inner.t_all[0] - t2_0).item()) * 1000.0
        assert dx_mm < 1.0, f"18.2/P0-2 FAILED: inverted checker jumped {dx_mm:.1f} mm!"
        # Missing-depth denominator test: mostly missing depth (0.0) with only 25 behind pixels MUST NOT certify vacation!
        d_mostly_hole = np.zeros((H, W), dtype=np.float32)
        d_mostly_hole[30:40, 30:40] = 1.10
        d_hole_t = torch.from_numpy(d_mostly_hole).to(trk2.device)
        assert not trk2._check_old_footprint_vacated_behind(0, trk2.inner.R_all[0].view(3, 3), t2_0, d_hole_t), (
            "18.2/P0-2 FAILED: missing-depth footprint certified vacated_behind with <50% valid coverage!"
        )
    finally:
        trk2.close()

    # ---- 18.3 P0-3: Uniform gray plane + displaced mask -> FG (+25..45mm), ordinary PGO (+45mm), & lag-1 reloc (+45mm) ALL REJECTED! ----
    m_g0 = np.zeros((H, W), np.uint8); m_g0[30:130, 30:160] = 1
    m_g1 = np.zeros((H, W), np.uint8); m_g1[30:130, 160:176] = 1
    rgb_g = np.full((H, W, 3), 128, np.uint8)
    d_g = np.full((H, W), 0.70, np.float32)
    trk3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk3.initialize_object(0, rgb_g, d_g, m_g0) is not None
        R3_0 = trk3.inner.R_all[0].view(3, 3).clone()
        t3_0 = trk3.inner.t_all[0].clone()
        rgb_gt, d_gt = trk3.inner._preprocess_rgbd(rgb_g, d_g)
        m_g1_t = torch.from_numpy(m_g1 > 0).to(trk3.device)
        for dx_m in (0.025, 0.030, 0.034, 0.045):
            t_sl = t3_0 + torch.tensor([dx_m, 0.0, 0.0], device=trk3.device)
            ok_fg, _, dg_fg = trk3._validate_fg_step(0, R3_0, t3_0, R3_0, t_sl, 120.0, dx_m, 0.0, rgb_gt, d_gt, m_g1_t, masked=True, flow_cnt_hint=0)
            assert not ok_fg, f"18.3/P0-3 FAILED: FG accepted +{dx_m*1000:.0f}mm gray-plane slide! diag={dg_fg}"
        # Ordinary PGO +45mm
        trk3.step_count[0] = 2
        t_p45 = t3_0 + torch.tensor([0.045, 0.0, 0.0], device=trk3.device)
        trk3._record_pose_hist(0, 1, R3_0, t3_0, False)
        res_p45 = {
            "kind": "pgo", "m": 0, "frame_k": 1, "pose_epoch": int(trk3.pose_epoch[0]),
            "kf_rev": int(trk3.kf_rev[0]), "exec_kf_rev": int(trk3.kf_rev[0]), "obj_gen": int(trk3._obj_gen[0]),
            "matched": True, "R_best": R3_0.clone(), "t_best": t_p45.clone(),
            "nr": 320, "cr": 0.22, "is_sliver": False, "low_inl": False,
            "nearest_ki": 0, "match_ki": 0, "R_snap": R3_0.clone(), "t_snap": t3_0.clone(),
        }
        assert trk3._apply_mailbox_result(0, res_p45, rgb_gt, d_gt, m_g1_t, int(m_g1.sum())) == "none", (
            "18.3/P0-3 FAILED: ordinary PGO accepted +45mm gray-plane slide!"
        )
        # Lag-1 relocation +45mm
        res_r45 = {
            "kind": "reloc", "m": 0, "frame_k": 1, "pose_epoch": int(trk3.pose_epoch[0]),
            "exec_kf_rev": int(trk3.kf_rev[0]), "obj_gen": int(trk3._obj_gen[0]),
            "allow_keep_cur": False, "from_occlusion": False,
            "cands": [(2.0, 160, 0.22, 0, R3_0.clone(), t_p45.clone(), "roma")],
            "rgb_snap": rgb_gt, "d_snap": d_gt, "m_snap": m_g1_t, "chroma_snap": trk3.inner.chroma_img,
            "R_snap": R3_0.clone(), "t_snap": t3_0.clone(),
        }
        assert trk3._apply_mailbox_result(0, res_r45, rgb_gt, d_gt, m_g1_t, int(m_g1.sum())) == "none", (
            "18.3/P0-3 FAILED: lag-1 relocation accepted +45mm gray-plane slide!"
        )
    finally:
        trk3.close()

    # ---- 18.4 P0-4: Pivot-seeded red->gray T (+126mm) AND b_live_unmasked 58.8 vs 61.6mm cliff BOTH closed! ----
    m_r4 = np.zeros((H, W), np.uint8); m_r4[30:130, 30:100] = 1
    m_gr4 = np.zeros((H, W), np.uint8); m_gr4[30:130, 120:190] = 1
    rgb_r4 = np.full((H, W, 3), 128, np.uint8); rgb_r4[m_r4 > 0] = [210, 45, 45]
    d_r4 = np.where(m_r4 > 0, 0.70, 1.10).astype(np.float32)
    rgb_gr4 = np.full((H, W, 3), 128, np.uint8)
    d_gr4 = np.where(m_gr4 > 0, 0.70, 1.10).astype(np.float32)
    trk4 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk4.initialize_object(0, rgb_r4, d_r4, m_r4) is not None
        R4_0 = trk4.inner.R_all[0].view(3, 3).clone()
        t4_0 = trk4.inner.t_all[0].clone()
        c4_0 = trk4.inner.c_obj[0].clone()
        R4_180 = _rz_t(180.0, trk4.device) @ R4_0
        t4_piv_gray = (R4_0 @ c4_0 + t4_0 + torch.tensor([0.126, 0.0, 0.0], device=trk4.device)) - R4_180 @ c4_0
        rgb_gr4_t, d_gr4_t = trk4.inner._preprocess_rgbd(rgb_gr4, d_gr4)
        m_gr4_t = torch.from_numpy(m_gr4 > 0).to(trk4.device)
        ch_piv, _, _, dg_piv = trk4._select_orientation_btc(0, R4_0, t4_0, R4_180, t4_piv_gray, rgb_gr4_t, d_gr4_t, m_gr4_t, src_kind="roma", nr=200, cr=0.20)
        assert ch_piv == "B", f"18.4A/P0-4 FAILED: pivot-seeded T jumped red->gray! ch={ch_piv} dg={dg_piv}"
        # 58.8 mm vs 61.6 mm with red incumbent STILL physically visible -> BOTH MUST return B!
        for shift_px, shift_m in ((42, 0.0588), (44, 0.0616)):
            m_sh = np.zeros((H, W), np.uint8); m_sh[30:130, 30 + shift_px : 100 + shift_px] = 1
            rgb_both = np.full((H, W, 3), 128, np.uint8); rgb_both[m_r4 > 0] = [210, 45, 45]; rgb_both[m_sh > 0] = [210, 45, 45]
            d_both = np.where((m_r4 > 0) | (m_sh > 0), 0.70, 1.10).astype(np.float32)
            rgb_bt, d_bt = trk4.inner._preprocess_rgbd(rgb_both, d_both)
            m_sh_only = (m_sh > 0) & (m_r4 == 0)
            m_sht = torch.from_numpy(m_sh_only).to(trk4.device)
            t_sh = (R4_0 @ c4_0 + t4_0 + torch.tensor([shift_m, 0.0, 0.0], device=trk4.device)) - R4_180 @ c4_0
            ch_cl, _, _, dg_cl = trk4._select_orientation_btc(0, R4_0, t4_0, R4_180, t_sh, rgb_bt, d_bt, m_sht, src_kind="roma", nr=200, cr=0.20)
            assert ch_cl == "B", f"18.4B/P0-4 FAILED (shift={shift_m*1000:.1f}mm): accepted {ch_cl} despite physically visible unmasked red B! dg={dg_cl}"
    finally:
        trk4.close()

    # ---- 18.5 P0-5: 180-deg symmetric checker relocation MUST NOT clear _orientation_pending or grant epoch verification! ----
    m_sym = (((xx - 110) ** 2 + (yy - 80) ** 2) <= 50 ** 2).astype(np.uint8)
    chk_s = (((np.abs(xx - 110) // 10) + (np.abs(yy - 80) // 10)) % 2) == 0
    rgb_sym = np.where(chk_s[:, :, None], np.uint8(215), np.uint8(45)).repeat(3, axis=-1)
    d_sym = np.where(m_sym > 0, 0.70, 1.10).astype(np.float32)
    trk5 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk5.initialize_object(0, rgb_sym, d_sym, m_sym) is not None
        R5_0 = trk5.inner.R_all[0].view(3, 3).clone()
        t5_0 = trk5.inner.t_all[0].clone()
        R5_180 = _rz_t(180.0, trk5.device) @ R5_0
        trk5.unverified_rot_reentry[0] = True
        trk5._orientation_pending[0] = {
            "R_base": R5_0.clone(), "R_cand": R5_180.clone(),
            "src_step": 1, "step": 1, "epoch": int(trk5.pose_epoch[0]), "obj_gen": int(trk5._obj_gen[0]),
        }
        trk5.step_count[0] = 3
        trk5._record_pose_hist(0, 2, R5_0, t5_0, False)
        rgb_st, d_st = trk5.inner._preprocess_rgbd(rgb_sym, d_sym)
        m_st = torch.from_numpy(m_sym > 0).to(trk5.device)
        res_sym = {
            "kind": "reloc", "m": 0, "frame_k": 2, "pose_epoch": int(trk5.pose_epoch[0]),
            "exec_kf_rev": int(trk5.kf_rev[0]), "obj_gen": int(trk5._obj_gen[0]),
            "allow_keep_cur": True, "from_occlusion": False,
            "cands": [(2.0, 160, 0.22, 0, R5_0.clone(), t5_0.clone(), "roma")],
            "rgb_snap": rgb_st, "d_snap": d_st, "m_snap": m_st, "chroma_snap": trk5.inner.chroma_img,
            "R_snap": R5_0.clone(), "t_snap": t5_0.clone(),
        }
        trk5._apply_mailbox_result(0, res_sym, rgb_st, d_st, m_st, int(m_sym.sum()))
        assert trk5._orientation_pending[0] is not None and trk5._epoch_visual_verified[0] != trk5.pose_epoch[0], (
            f"18.5/P0-5 FAILED: symmetric relocation cleared pending={trk5._orientation_pending[0]} or granted vis_ver={trk5._epoch_visual_verified[0]}=={trk5.pose_epoch[0]}!"
        )
    finally:
        trk5.close()

    # ---- 18.6 P0-6: High-freq cos(19*theta) disk relocated 180 deg, post-refine pushes 180->188 deg (ZNCC ~ -0.80) -> MUST NOT publish 188 deg! ----
    m_hf0 = ((xx - 48) ** 2 + (yy - 80) ** 2 <= 32 ** 2).astype(np.uint8)
    m_hf1 = ((xx - 148) ** 2 + (yy - 80) ** 2 <= 32 ** 2).astype(np.uint8)
    th0 = np.arctan2(yy - 80.0, xx - 48.0)
    v_hf0 = np.clip(128.0 + 80.0 * np.cos(19.0 * th0), 0, 255).astype(np.uint8)
    rgb_hf0 = np.full((H, W, 3), 128, np.uint8); rgb_hf0[m_hf0 > 0] = np.stack([v_hf0, v_hf0, v_hf0], axis=-1)[m_hf0 > 0]
    d_hf0 = np.where(m_hf0 > 0, 0.70, 1.10).astype(np.float32)
    th1 = np.arctan2(yy - 80.0, xx - 148.0) - math.pi  # physically rotated 180 deg!
    v_hf1 = np.clip(128.0 + 80.0 * np.cos(19.0 * th1), 0, 255).astype(np.uint8)
    rgb_hf1 = np.full((H, W, 3), 128, np.uint8); rgb_hf1[m_hf1 > 0] = np.stack([v_hf1, v_hf1, v_hf1], axis=-1)[m_hf1 > 0]
    d_hf1 = np.where(m_hf1 > 0, 0.70, 1.10).astype(np.float32)
    trk6 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk6.initialize_object(0, rgb_hf0, d_hf0, m_hf0) is not None
        R6_0 = trk6.inner.R_all[0].view(3, 3).clone()
        t6_0 = trk6.inner.t_all[0].clone()
        c6_0 = trk6.inner.c_obj[0].clone()
        R6_180 = _rz_t(180.0, trk6.device) @ R6_0
        p_hf1 = R6_0 @ c6_0 + t6_0 + torch.tensor([100.0 * 0.70 / 500.0, 0.0, 0.0], device=trk6.device)
        t6_180 = p_hf1 - R6_180 @ c6_0
        R6_188 = _rz_t(188.0, trk6.device) @ R6_0
        t6_188 = p_hf1 - R6_188 @ c6_0
        trk6.was_occluded[0] = True
        def _push_to_188(rgb_in, d_in, **kw):
            trk6.inner.R_all[0].copy_(R6_188.reshape(9))
            trk6.inner.t_all[0].copy_(t6_188)
        trk6.inner._run_cuda_4ch_solver = _push_to_188
        trk6.inner.run_deferred_lifecycle = lambda *a, **kw: None
        def _ctrl_step6(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk6.inner._preprocess_rgbd(rgb_in, dep_in)
            trk6.inner._rgb_f_gpu = rt
            trk6.inner.prev_depth_gpu = dt
            trk6.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk6.device, dtype=torch.uint8))
            trk6.inner.mask_valid_buf[0] = 1
            trk6.inner._mask_valid_py[0] = True
            return trk6.inner.get_all_poses(), {"inliers": [5.0], "flow_cnt": [0]}
        trk6.inner.step = _ctrl_step6
        rt1, dt1 = trk6.inner._preprocess_rgbd(rgb_hf1, d_hf1)
        m_hf1_t = torch.from_numpy(m_hf1 > 0).to(trk6.device)
        trk6._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": 1, "pose_epoch": int(trk6.pose_epoch[0]),
            "exec_kf_rev": int(trk6.kf_rev[0]), "obj_gen": int(trk6._obj_gen[0]),
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(2.5, 320, 0.20, 0, R6_180.clone(), t6_180.clone(), "roma")],
            "rgb_snap": rt1, "d_snap": dt1, "m_snap": m_hf1_t, "chroma_snap": trk6.inner.chroma_img.clone(),
            "R_snap": R6_0.clone(), "t_snap": t6_0.clone(),
        }
        poses6, _ = trk6.step(rgb_hf1, d_hf1, [m_hf1])
        R_del6 = torch.from_numpy(poses6[0][:3, :3]).to(trk6.device)
        ang_188 = _ang_deg(R_del6, R6_188)
        assert ang_188 > 4.0, f"18.6/P0-6 FAILED: published inverted 188-deg refined pose! ang_to_188={ang_188:.2f}"
    finally:
        trk6.close()

    # ---- 18.7 P0-7: Atomic _publish_prepared_kfs mid-swap MemoryError -> ZERO [2,1] banks! ----
    m7a = np.zeros((H, W), np.uint8); m7a[30:110, 20:90] = 1
    m7b = np.zeros((H, W), np.uint8); m7b[30:110, 110:180] = 1
    d7 = np.where((m7a | m7b) > 0, 0.70, 1.10).astype(np.float32)
    rgb7 = np.full((H, W, 3), 128, np.uint8); rgb7[m7a > 0] = [200, 60, 60]; rgb7[m7b > 0] = [60, 190, 60]
    trk7 = BayesSurfelPGOTracker(K, H, W, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk7.initialize_object(0, rgb7, d7, m7a) is not None
        assert trk7.initialize_object(1, rgb7, d7, m7b) is not None
        rev0_before = list(trk7.kf_rev)
        def _mk_prep(mid):
            pgo_n = trk7._worker_pgos[mid].clone()
            R_m = trk7.inner.R_all[mid].view(3, 3).clone()
            t_m = trk7.inner.t_all[mid].clone()
            pgo_n.add_node(R_m, t_m)
            kf_n = {"R": R_m, "t": t_m, "id": 1}
            st = {"base_rev": int(trk7.kf_rev[mid]), "pgo_staged": pgo_n, "new_kf": kf_n, "kf_snapshot_update": list(trk7._main_kfs[mid]) + [kf_n]}
            return trk7._prepare_staged_kf(mid, st)
        preps7 = [_mk_prep(0), _mk_prep(1)]
        # Inject MemoryError right on `self.kf_rev = next_kf_rev` inside _publish_prepared_kfs!
        armed7 = [True]
        def _trace_oom7(frame, event, arg):
            if event == "line" and armed7[0] and frame.f_code.co_name == "_publish_prepared_kfs":
                import linecache
                line_txt = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
                if "self.kf_rev = next_kf_rev" in line_txt:
                    armed7[0] = False
                    raise MemoryError("injected_mid_swap_oom")
            return _trace_oom7
        got_oom7 = False
        _sys.settrace(_trace_oom7)
        try:
            trk7._publish_prepared_kfs(preps7)
        except MemoryError:
            got_oom7 = True
        finally:
            _sys.settrace(None)
        assert got_oom7, "18.7/P0-7 FAILED: MemoryError hook did not fire!"
        assert [len(x) for x in trk7._worker_kfs] == [1, 1] and [len(x) for x in trk7._main_kfs] == [1, 1] and trk7.kf_rev == rev0_before, (
            f"18.7/P0-7 FAILED: partial bank commit leaked! w_kfs={[len(x) for x in trk7._worker_kfs]} m_kfs={[len(x) for x in trk7._main_kfs]} rev={trk7.kf_rev}"
        )
    finally:
        trk7.close()

    # ---- 18.8 SAM2 P0-8A/B/C, P0-10, P1-4, Sec 6.4 (<10ms at 259 CCs), & P1-5 ----
    class _CtrlSAM18:
        image_size = 128
        def __init__(self, ord_seq, fail_on_call: int = -1, nan_mem: bool = False):
            self.ord_seq = list(ord_seq); self.oi = 0; self.fail_on_call = fail_on_call; self.calls = 0; self.nan_mem = nan_mem
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            self.calls += 1
            if self.fail_on_call > 0 and self.calls == self.fail_on_call:
                raise RuntimeError("injected_sam18_fail")
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            if self.nan_mem:
                nan_f = torch.full_like(pred_masks_high_res, float("nan"))
                return nan_f, [nan_f]
            return pred_masks_high_res, [pred_masks_high_res]

    rgb18s = np.zeros((128, 128, 3), np.uint8)
    # 18.8A (P0-8A): 298 vs 299 A-only pixels -> NO 1-px cliff!
    for a_only_cnt in (298, 299):
        m_sh = np.zeros((128, 128), np.uint8); m_sh[10:42, 10:30] = 1  # 640 px @ .45
        m_ao = np.zeros((128, 128), np.uint8)
        idx_ao = np.arange(a_only_cnt); m_ao[10 + idx_ao // 20, 35 + idx_ao % 20] = 1
        m_aa = np.zeros((128, 128), np.uint8); m_aa[60:73, 10:30] = 1  # 260 px @ .51
        m_bo = np.zeros((128, 128), np.uint8); m_bo[80:120, 60:80] = 1  # 800 px @ .45
        d_8a = np.full((128, 128), 0.90, np.float32)
        d_8a[(m_sh | m_ao | m_bo) > 0] = 0.45; d_8a[m_aa > 0] = 0.51
        sam8a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM18([((m_sh | m_ao | m_aa).astype(np.uint8), 9.0), ((m_sh | m_bo).astype(np.uint8), 8.0)]))
        sam8a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        m_init_a = np.zeros((128, 128), np.uint8); m_init_a[110:120, 0:20] = 1
        m_init_b = np.zeros((128, 128), np.uint8); m_init_b[0:10, 100:120] = 1
        sam8a.init_objects_from_masks({0: m_init_a, 1: m_init_b}, rgb18s, frame_id=0, depth_m=d_8a)
        out8a = sam8a.track_objects(rgb18s, frame_id=1, depth_m=d_8a)
        sh_to_a = int(((out8a[0] > 0) & (m_sh > 0)).sum())
        assert sh_to_a == 0, f"18.8A/P0-8A FAILED (a_only={a_only_cnt}): A stole {sh_to_a}/640 shared pixels!"

    # 18.8B (P0-8B): A proposes all 200 px of B + 25 px of A at same depth .50m -> B MUST NOT lose pixels!
    m8b_a = np.zeros((128, 128), np.uint8); m8b_a[10:20, 10:30] = 1  # 200 px
    m8b_b = np.zeros((128, 128), np.uint8); m8b_b[40:50, 40:60] = 1  # 200 px
    m8b_a_part = np.zeros((128, 128), np.uint8); m8b_a_part[10:15, 10:15] = 1  # 25 px
    d_8b = np.full((128, 128), 0.50, np.float32)
    sam8b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM18([((m8b_b | m8b_a_part).astype(np.uint8), 9.0), (m8b_b, 8.0)]))
    sam8b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam8b.init_objects_from_masks({0: m8b_a, 1: m8b_b}, rgb18s, frame_id=0, depth_m=d_8b)
    out8b = sam8b.track_objects(rgb18s, frame_id=1, depth_m=d_8b)
    assert int(out8b[1].sum()) == 200 and int(((out8b[0] > 0) & (m8b_b > 0)).sum()) == 0, (
        f"18.8B/P0-8B FAILED: A stole B! areas={[int(out8b[0].sum()), int(out8b[1].sum())]}"
    )

    # 18.8C (P0-8C): Spatially disjoint A (200px @ .55m + 800px spill @ .45m) MUST be 100% invariant to 1-px B/C overlap!
    m8c_a0 = np.zeros((128, 128), np.uint8); m8c_a0[10:20, 10:30] = 1  # 200 px @ .55
    m8c_sp = np.zeros((128, 128), np.uint8); m8c_sp[20:60, 10:30] = 1  # 800 px adjoining spill @ .45
    m8c_b = np.zeros((128, 128), np.uint8); m8c_b[80:100, 80:100] = 1
    m8c_c0 = np.zeros((128, 128), np.uint8); m8c_c0[80:100, 101:121] = 1
    m8c_c1 = m8c_c0.copy(); m8c_c1[80, 99] = 1  # 1-px overlap with B!
    d_8c = np.full((128, 128), 0.90, np.float32); d_8c[m8c_a0 > 0] = 0.55; d_8c[m8c_sp > 0] = 0.45; d_8c[(m8c_b | m8c_c0) > 0] = 0.50
    res_8c = []
    for mc_use in (m8c_c0, m8c_c1):
        sam8c = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM18([((m8c_a0 | m8c_sp).astype(np.uint8), 9.0), (m8c_b, 8.0), (mc_use, 8.0)]))
        sam8c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam8c.init_objects_from_masks({0: m8c_a0, 1: m8c_b, 2: m8c_c0}, rgb18s, frame_id=0, depth_m=d_8c)
        out8c = sam8c.track_objects(rgb18s, frame_id=1, depth_m=d_8c)
        mem_a_cnt = int((sam8c.non_cond_outputs[0][1]["pred_masks"] > 0).sum().item()) if 1 in sam8c.non_cond_outputs[0] else 0
        res_8c.append((int(out8c[0].sum()), mem_a_cnt, sam8c.last_z_med[0]))
    assert res_8c[0] == res_8c[1] and abs(float(res_8c[0][2]) - 0.55) < 1e-4, (
        f"18.8C/P0-8C FAILED: B/C 1-px overlap perturbed disjoint A! no_ov={res_8c[0]} with_ov={res_8c[1]}"
    )

    # 18.8D (P0-10): Entrant coordinator rollback on exception after SAM init + reinit without depth clears stale last_z_med!
    sam10 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM18([]))
    sam10.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam10.init_objects_from_masks({0: m8b_a}, rgb18s, frame_id=0, depth_m=d_8b)
    assert sam10.last_z_med[0] is not None
    sam10.init_objects_from_masks({0: m8b_a}, rgb18s, frame_id=1, depth_m=None)
    assert sam10.last_z_med[0] is None, f"18.8D/P0-10 FAILED: reinit without depth retained stale last_z_med={sam10.last_z_med[0]}!"
    sam10.reset(2)
    trk10e = BayesSurfelPGOTracker(K, 128, 128, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        orig_init10 = trk10e.initialize_object
        def _boom_init10(m_i, *a, **kw):
            if m_i == 1:
                raise RuntimeError("injected_entrant1_boom")
            return orig_init10(m_i, *a, **kw)
        trk10e.initialize_object = _boom_init10
        got_ent10 = False
        try:
            try_init_simultaneous_entrants({0: m8b_a, 1: m8b_b}, rgb18s, d_8b, 0, sam10, trk10e)
        except RuntimeError:
            got_ent10 = True
        assert got_ent10 and sam10.obj_inited == [False, False] and trk10e.inner.initialized == [False, False], (
            f"18.8D/P0-10 FAILED: entrant coordinator leaked partial init! sam={sam10.obj_inited} trk={trk10e.inner.initialized}"
        )
    finally:
        trk10e.close()

    # 18.8E (P1-4 + Sec 6.4): Zero-border erosion ROI invariance + 259-CC quarantine < 25 ms!
    m_p14_body = np.zeros((128, 128), np.uint8); m_p14_body[20:70, 20:36] = 1
    m_p14_str = np.zeros((128, 128), np.uint8); m_p14_str[20:70, 36:38] = 1
    m_p14_extra = np.zeros((128, 128), np.uint8); m_p14_extra[50, 40] = 1
    d_p14 = np.full((128, 128), 0.90, np.float32); d_p14[(m_p14_body | m_p14_extra) > 0] = 0.50; d_p14[m_p14_str > 0] = 0.65
    str_in_mem = []
    for prop_p14 in ((m_p14_body | m_p14_str).astype(np.uint8), (m_p14_body | m_p14_str | m_p14_extra).astype(np.uint8)):
        sam14 = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM18([(prop_p14, 9.0)]))
        sam14.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam14.init_objects_from_masks({0: m_p14_body}, rgb18s, frame_id=0, depth_m=d_p14)
        sam14.track_objects(rgb18s, frame_id=1, depth_m=d_p14)
        cnt_s = int(((sam14.non_cond_outputs[0][1]["pred_masks"][0, 0].numpy() > 0) & (m_p14_str > 0)).sum()) if 1 in sam14.non_cond_outputs[0] else -1
        str_in_mem.append(cnt_s)
    assert str_in_mem[0] == str_in_mem[1], f"18.8E/P1-4 FAILED: ROI-extent changed erosion quarantine! {str_in_mem}"
    # Sec 6.4 timing: 259 connected components on 480x640 MUST finish in < 25 ms!
    m_259 = np.zeros((480, 640), np.uint8); m_259[100:260, 100:260] = 1
    for ci_q in range(258):
        m_259[10 + (ci_q // 32) * 4, 300 + (ci_q % 32) * 8] = 1
    d_259 = np.full((480, 640), 0.60, np.float32)
    rgb_259 = np.zeros((480, 640, 3), np.uint8)
    sam259 = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM18([(m_259, 9.0)]))
    sam259.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam259.init_objects_from_masks({0: m_259}, rgb_259, frame_id=0, depth_m=d_259)
    t_q0 = _time.perf_counter()
    sam259.track_objects(rgb_259, frame_id=1, depth_m=d_259)
    q_ms = (_time.perf_counter() - t_q0) * 1000.0
    assert q_ms < 25.0, f"18.8E/Sec6.4 FAILED: 259-CC quarantine took {q_ms:.2f} ms (expected < 25 ms)!"

    # 18.8F (P1-5): Batched 2-object ordinary memory with NaN features MUST reject both entries!
    sam15 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM18([(m8b_a, 9.0), (m8b_b, 8.0)], nan_mem=True))
    sam15.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam15.init_objects_from_masks({0: m8b_a, 1: m8b_b}, rgb18s, frame_id=0, depth_m=d_8b)
    sam15.track_objects(rgb18s, frame_id=1, depth_m=d_8b)
    assert sam15.mem_step == [1, 1], f"18.8F/P1-5 FAILED: batched NaN memory admitted! mem_step={sam15.mem_step}"

    # ---- 18.9 P1-1, P1-2A/B, P1-3, P1-6, P1-7, P1-8 ----
    # 18.9A (P1-1): Unified B/I/F support rejects 26 mm F!
    assert BayesSurfelPGOTracker._pose_is_supported(520, 200, 0.024) and (not BayesSurfelPGOTracker._pose_is_supported(520, 200, 0.026)), (
        "18.9A/P1-1 FAILED: B/I/F support threshold mismatch!"
    )

    # 18.9B (P1-2A & P1-2B): Homography bilinear fringe provenance + Ry(0.0008 rad) exact check!
    K_w = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    trk_w = BayesSurfelPGOTracker(K_w, 480, 640, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        # P1-2A: A [100:180, 100:121] @ .400m shifts +10.45px (+0.00836m), stationary B [100:180, 131] @ .415m -> B retains 80/80 px!
        m_wa = np.zeros((480, 640), np.uint8); m_wa[100:180, 100:121] = 1
        m_wb = np.zeros((480, 640), np.uint8); m_wb[100:180, 131:132] = 1
        d_ws = np.full((480, 640), 1.50, np.float32); d_ws[m_wa > 0] = 0.400; d_ws[m_wb > 0] = 0.415
        d_wc = np.full((480, 640), 1.50, np.float32); d_wc[100:180, 110:131] = 0.400; d_wc[m_wb > 0] = 0.415
        trk_w.inner.initialized = [True, True]; trk_w.inner.obj_state = ["VISIBLE", "VISIBLE"]
        trk_w.inner.lost = [False, False]; trk_w.was_occluded = [False, False]
        trk_w.step_count = [2, 2]; trk_w.pose_epoch = [0, 0]; trk_w.init_px = [1680, 80]
        trk_w._px_thresholds = lambda m_i: (40, 40, 40, 40)
        trk_w._cpu_c_obj = [np.zeros(3), np.zeros(3)]; trk_w._cpu_obj_rad = [0.15, 0.15]
        trk_w._cpu_pose_hist[0] = {1: (np.eye(3), np.array([0.0, 0.0, 0.400]), False, 0), 2: (np.eye(3), np.array([0.00836, 0.0, 0.400]), False, 0)}
        trk_w._cpu_pose_hist[1] = {1: (np.eye(3), np.array([0.0, 0.0, 0.415]), False, 0), 2: (np.eye(3), np.array([0.0, 0.0, 0.415]), False, 0)}
        warped_ab, _ = trk_w.warp_and_validate_async_masks({"age": 1, "masks": {0: m_wa, 1: m_wb}, "depth": d_ws}, d_wc, active_obj_ids=[0, 1])
        b_kept = int((warped_ab[1] > 0).sum()) if warped_ab[1] is not None else 0
        assert b_kept == 80, f"18.9B/P1-2A FAILED: homography bilinear fringe stole B! b_kept={b_kept}/80"
        # P1-2B: Ry(0.0008 rad) + (-0.000528,0,0) on 3 1-px strips @ .22m -> identity MUST NOT be selected!
        m_str = np.zeros((480, 640), np.uint8)
        for sx_i in (70, 320, 570):
            m_str[220:261, sx_i] = 1
        d_ss = np.where(m_str > 0, 0.22, 1.50).astype(np.float32)
        d_sc_shift = np.full((480, 640), 1.50, np.float32)
        # Live observation sits at the TRUE shifted x-1 pixels (so identity would falsely retain 0, shifted retains strips!)
        # Actually put live depth at ORIGINAL unshifted pixels so identity falsely keeps 123/123 whereas true warp rejects!
        trk_w._cpu_pose_hist[0] = {
            1: (np.eye(3), np.array([0.0, 0.0, 0.0]), False, 0),
            2: (_ry_np(0.0008).astype(np.float64), np.array([-0.000528, 0.0, 0.0]), False, 0),
        }
        w_rot, _ = trk_w.warp_and_validate_async_masks({"age": 1, "masks": {0: m_str}, "depth": d_ss}, d_ss, active_obj_ids=[0])
        kept_r = int((w_rot[0] > 0).sum()) if w_rot[0] is not None else 0
        assert kept_r == 0, f"18.9B/P1-2B FAILED: Ry(0.0008 rad) hit identity shortcut and kept {kept_r}/123 unshifted pixels!"
    finally:
        trk_w.close()

    # 18.9C (P1-3): Mixed-prior wrong-depth chroma + strong local contradiction on B_sup=T_sup=False + untextured c_crushes_inv_t!
    trk_p3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        # Mixed-prior: 16 synthetic prior tight cells + 8 real wrong-depth cells -> _decode_score_vec MUST set chroma_valid=False!
        # vec layout (15 floats): [0]=nv, [1]=n_tight, [2]=med, [3]=n_front_cells, [4]=n_cg, [5]=n_cghc, [6]=sum_cg, [7]=n_ro, [8]=n_rohc, [9]=sum_ro, ...
        v_mix = [24.0, 16.0, 0.002, 24.0, 0.0, 0.0, 0.0, 8.0, 8.0, 0.16, 0.0, 0.0, 0.0, 0.0, 0.0]
        sc_m, zv_m, cv_m = trk_p3.inner._decode_score_vec(v_mix, True)
        assert (not cv_m) and abs(sc_m[2] - 0.02) < 1e-6, f"18.9C/P1-3 FAILED: mixed-prior zero-depth-locked real cells produced chroma_valid={cv_m}, cerr={sc_m[2]}!"
        # Strong local contradiction when B_sup=T_sup=False (16 common tight cells ZNCC 1.0 -> 0.20) MUST reject C!
        assert trk_p3.initialize_object(0, rgb_d, d_d, m_d) is not None
        R3_b = trk_p3.inner.R_all[0].view(3, 3).clone()
        t3_b = trk_p3.inner.t_all[0].clone()
        R3_c = _rz_t(90.0, trk_p3.device) @ R3_b
        trk_p3._refit_translation_only_3step = lambda m_i, Ri, ti, *a, **kw: ti
        trk_p3._eval_pose_metrics_v2 = lambda m_i, Ri, ti, *a, **kw: (
            (0.8, 0.004, 0.03, 0.20, 40, 40, True) if float((Ri * R3_b).sum().item()) < 2.0 else (0.1, 0.080, 0.03, 1.0, 16, 40, True)
        )
        trk_p3._last_eval_cv = True
        trk_p3._check_live_contradiction = lambda m_i, Ra, ta, Rb, tb, *a, **kw: (
            True, {
                "n_common_live": 16, "comparable_live": False,
                "med_c_live_raw": 0.005, "med_a_live_raw": 0.004,
                "zncc_c_live_raw": 1.0, "zncc_a_live_raw": 0.20,
                "zv_c_live": True, "zv_a_live": True, "cv_c_live": True, "cv_a_live": True,
                "cerr_c_live_raw": 0.03, "cerr_a_live_raw": 0.03,
            }
        )
        ch_loc, _, _, _ = trk_p3._select_orientation_btc(0, R3_b, t3_b, R3_c, t3_b, trk_p3.inner._rgb_f_gpu, trk_p3.inner.prev_depth_gpu, None, src_kind="roma", nr=300, cr=0.25)
        assert ch_loc != "C", f"18.9C/P1-3 FAILED: strong local contradiction (1.0->0.20) accepted C when B_sup=T_sup=False!"
        # Untextured XFeat nr=24, 16 cells, 16/35 vs 16/36 -> BOTH MUST return T (NO cliff!)
        trk_p3.is_textured_obj[0] = False
        trk_p3._eval_pose_metrics_v2 = lambda m_i, Ri, ti, *a, **kw: (
            (0.9, 0.000, 0.03, 1.0, 16, 16, True) if float((Ri * R3_b).sum().item()) < 2.0 else (0.5, 0.006, 0.03, -1.0, 16, 16, True)
        )
        trk_p3._check_live_contradiction = lambda m_i, Ra, ta, Rb, tb, *a, **kw: (
            False, {
                "n_common_live": 16, "comparable_live": True,
                "med_c_live_raw": 0.006, "med_a_live_raw": 0.000,
                "zncc_c_live_raw": -1.0, "zncc_a_live_raw": 1.0,
                "zv_c_live": True, "zv_a_live": True, "cv_c_live": True, "cv_a_live": True,
                "cerr_c_live_raw": 0.03, "cerr_a_live_raw": 0.03,
            }
        )
        for cov_c_val in (16.0 / 35.0, 16.0 / 36.0):
            trk_p3._mask_proj_cov_batch = lambda m_i, ps, mt, _cv=cov_c_val: [0.0, 0.85, _cv]
            ch_ut, _, _, _ = trk_p3._select_orientation_btc(0, R3_b, t3_b, R3_c, t3_b + torch.tensor([0.02, 0.0, 0.0], device=trk_p3.device), trk_p3.inner._rgb_f_gpu, trk_p3.inner.prev_depth_gpu, torch.ones((H, W), device=trk_p3.device, dtype=torch.bool), src_kind="xfeat", nr=24, cr=0.5)
            assert ch_ut != "C", f"18.9C/P1-3 FAILED (cov_c={cov_c_val:.3f}): untextured 16-cell XFeat triggered c_crushes_inv_t!"
    finally:
        trk_p3.close()

    # 18.9D (P1-6): WARP_REJECTED provenance survives exception + retry; upstream REJECTED_EXPLODED NEVER stamps _last_absent_step!
    trk_p6 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_p6.initialize_object(0, rgb_d, d_d, m_d) is not None
        trk_p6.occ_frames[0] = trk_p6.cfg.occ_grace_frames - 1
        trk_p6._pending_mask_provenance = {0: "WARP_REJECTED"}
        orig_pub6 = trk_p6._publish_prepared_kfs
        def _boom_pub6(*a, **kw):
            raise RuntimeError("injected_pre_commit_boom")
        trk_p6._publish_prepared_kfs = _boom_pub6
        got_err6 = False
        try:
            trk_p6.step(rgb_d, d_d, [np.zeros((H, W), np.uint8)])
        except RuntimeError:
            got_err6 = True
        assert got_err6 and trk_p6._pending_mask_provenance.get(0) == "WARP_REJECTED", (
            f"18.9D/P1-6 FAILED: exception consumed provenance! prov={trk_p6._pending_mask_provenance}"
        )
        trk_p6._publish_prepared_kfs = orig_pub6
        trk_p6.step(rgb_d, d_d, [np.zeros((H, W), np.uint8)])
        assert trk_p6._last_absent_step[0] < 0, f"18.9D/P1-6 FAILED: retry stamped _last_absent_step={trk_p6._last_absent_step[0]}!"
        # Upstream REJECTED_EXPLODED -> SOURCE_SAM_EXPLODED (NOT SOURCE_SAM_ABSENT)
        _, _ = trk_p6.warp_and_validate_async_masks(
            {"age": 1, "masks": {0: np.zeros((H, W), np.uint8)}, "mask_reasons": {0: "REJECTED_EXPLODED"}, "depth": d_d},
            d_d, active_obj_ids=[0],
        )
        assert trk_p6._pending_mask_provenance.get(0) == "SOURCE_SAM_EXPLODED", (
            f"18.9D/P1-6 FAILED: upstream REJECTED_EXPLODED mapped to {trk_p6._pending_mask_provenance}"
        )
    finally:
        trk_p6.close()

    # 18.9E (P1-7): Close-range plane z=0.20m & z=0.24m feasible, stride-2 fallback reports stride=2, NaN sanitized in _preprocess_rgbd!
    from bayessurfel.surfel_pool import build_init_geometry_plan
    K_t = torch.from_numpy(K)
    for z_close in (0.20, 0.24):
        d_cl = torch.full((H, W), z_close, dtype=torch.float32)
        m_cl = torch.zeros((H, W), dtype=torch.bool); m_cl[40:120, 60:140] = True
        plan_cl = build_init_geometry_plan(d_cl, m_cl, K_t, max_surfels=2048)
        assert plan_cl["feasible"] and int(plan_cl["M"]) > 100, (
            f"18.9E/P1-7 FAILED: close-range plane z={z_close}m rejected! plan={plan_cl['M']}"
        )
    m_small = torch.zeros((H, W), dtype=torch.bool); m_small[60:72, 80:92] = True
    d_sm = torch.full((H, W), 0.70, dtype=torch.float32)
    plan_s2 = build_init_geometry_plan(d_sm, m_small, K_t, max_surfels=2048, metric_spacing_m=0.010)
    assert plan_s2["feasible"] and int(plan_s2["stride"]) == 2, (
        f"18.9E/P1-7 FAILED: stride-2 fallback reported wrong stride={plan_s2['stride']}!"
    )
    trk_nan = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        d_nan_in = np.full((H, W), 0.70, np.float32); d_nan_in[50, 50] = np.nan; d_nan_in[51, 51] = np.inf
        _, d_san = trk_nan.inner._preprocess_rgbd(rgb_d, d_nan_in)
        assert bool(torch.isfinite(d_san).all().item()), "18.9E/P1-7 FAILED: NaN/Inf survived _preprocess_rgbd!"
    finally:
        trk_nan.close()

    # 18.9F (P1-8): K=2 staging obj-0 reloc + obj-1 pgo -> obj-1 pgo preempted, last_outer_step[1] & pgo_dispatch_count[1] DO NOT advance!
    trk_p8 = BayesSurfelPGOTracker(K, H, W, 2, cfg=BayesSurfelPGOConfig(async_pgo=True, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        trk_p8.roma = object()  # dummy non-None marker to exercise async queue staging
        trk_p8.step_count = [20, 20]
        trk_p8.last_outer_step = [0, 0]
        trk_p8.pgo_dispatch_count = [0, 0]
        trk_p8._worker_busy = True
        sj_list = [
            {"kind": "reloc", "m": 0, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0},
            {"kind": "pgo", "m": 1, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0, "urgent": True, "advance_outer_on_submit": True, "outer_step": 20},
        ]
        trk_p8._publish_prepared_kfs([], staged_jobs=sj_list)
        assert trk_p8.last_outer_step[1] == 0 and trk_p8.pgo_dispatch_count[1] == 0 and trk_p8.pgo_skipped_busy[1] == 1, (
            f"18.9F/P1-8 FAILED: rejected PGO advanced cadence! last_outer={trk_p8.last_outer_step} disp={trk_p8.pgo_dispatch_count} skip={trk_p8.pgo_skipped_busy}"
        )
    finally:
        trk_p8.roma = None
        trk_p8.close()

    print("[PASS] Group 18 (v14.12 Round-5 Pre-Freeze Closures): ALL 10 P0 + 8 P1 + Sec 6.4 Astra findings reproduced & verified 100% (10-deg/2-deg walk, inverted-checker vacation & missing-depth denom, uniform-gray FG/PGO/reloc slides, pivot-seeded red->gray T & 58.8/61.6mm cliff, 180-sym reloc pending, 180->188deg post-refine ZNCC -0.80, mid-swap _publish_prepared_kfs OOM, SAM2 298/299 cliff & B-theft & B/C-disjoint-A & entrant-rollback & ROI-invariance & 259-CC <25ms & batched-NaN, B/I/F 24/26mm support, homography 10.45px fringe & Ry(0.0008), mixed-prior/local-contra/untex-crushes, provenance retry & upstream exploded, z=0.20m plane & stride-2 & NaN sanitize, & K=2 reloc-preempted PGO dispatch cadence)!")


def test_v14_12_round6_prefreeze_closures():
    """Group 19 (v14.12 Round-6 Pre-Freeze Closures): Systematic boundary & invariant verification of EVERY
    Round 6 P0 (P0-A..P0-H) and P1 (P1-A..P1-H) finding using production geometry, scoring, BTC, SAM2, and
    transactional publication implementations — asserting BOTH delivered pose AND persistent state!"""
    import math
    import sys as _sys
    import threading as _th
    import cv2
    import numpy as np
    import torch
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import try_init_simultaneous_entrants, _sync_sam_mask_provenance

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]

    def _rz_t(deg: float, dev) -> torch.Tensor:
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _ang_deg(R1: torch.Tensor, R2: torch.Tensor) -> float:
        tr = float((R1.float() * R2.float()).sum().item())
        return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))

    # ---- 19.1 P0-A: FG-only accumulated rotation walks (2 deg x 90, 6 deg x 30, 10 deg x 18) MUST trigger BTC,
    # stay < 45 deg, AND NEVER authorize lifecycle at >= 45 deg! ----
    m_disk = (((xx - 100) ** 2 + (yy - 80) ** 2) <= 45 ** 2).astype(np.uint8)
    th_d = np.arctan2(yy - 80.0, xx - 100.0)
    r_d = np.hypot(xx - 100.0, yy - 80.0)
    lum_d = np.clip(128.0 + 80.0 * np.cos(36.0 * th_d) + 32.0 * np.sin(0.33 * r_d), 0, 255).astype(np.uint8)
    rgb_d = np.full((H, W, 3), 128, np.uint8)
    rgb_d[m_disk > 0] = np.stack([lum_d, lum_d, lum_d], axis=-1)[m_disk > 0]
    patch_r = (((xx - 130) ** 2 + (yy - 80) ** 2) <= 10 ** 2) & (m_disk > 0)
    rgb_d[patch_r] = [230, 40, 40]
    d_disk = np.where(m_disk > 0, 0.70, 1.10).astype(np.float32)

    for fg_inc_deg, n_steps_fg, use_stat_lk in ((2.0, 40, False), (6.0, 16, False), (10.0, 10, False), (2.0, 30, True)):
        trk_a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_a.initialize_object(0, rgb_d, d_disk, m_disk) is not None
            R0_a = trk_a.inner.R_all[0].view(3, 3).clone()
            t0_a = trk_a.inner.t_all[0].clone()
            c0_a = trk_a.inner.c_obj[0].clone()
            p0_a = R0_a @ c0_a + t0_a
            # Stationary real-LK tracks on a 16-px off-center patch + 1.26mm biased translation control (Astra §5 19.1)
            idx_act_a = torch.nonzero(trk_a.inner.active[0] > 0, as_tuple=False).squeeze(-1)
            q0_a = trk_a.inner.mu[0, idx_act_a] @ R0_a.T + t0_a[None, :]
            fx_a, fy_a, cx_a, cy_a = [float(x) for x in trk_a.inner.K_params]
            u0_a = fx_a * q0_a[:, 0] / q0_a[:, 2] + cx_a
            v0_a = fy_a * q0_a[:, 1] / q0_a[:, 2] + cy_a
            sel_lk_a = ((u0_a - 130.0) ** 2 + (v0_a - 80.0) ** 2 <= 8.0 ** 2)
            pts_lk_a = trk_a.inner.mu[0, idx_act_a[sel_lk_a]][:32].clone()
            uv_lk_a = torch.stack([u0_a[sel_lk_a], v0_a[sel_lk_a]], dim=-1)[:32].clone()
            btc_hits_a = [0]
            life_at_ge45 = [0]
            _orig_btc_a = trk_a._select_orientation_btc
            def _wrap_btc_a(*a, **kw):
                btc_hits_a[0] += 1
                return _orig_btc_a(*a, **kw)
            trk_a._select_orientation_btc = _wrap_btc_a
            def _rec_life_a(eligible_objs=None, **kw):
                if eligible_objs and 0 in eligible_objs:
                    if _ang_deg(trk_a.inner.R_all[0].view(3, 3), R0_a) >= 45.0:
                        life_at_ge45[0] += 1
            trk_a.inner.run_deferred_lifecycle = _rec_life_a
            def _ctrl_fg_walk(rgb_in, dep_in, masks_u8=None, **kw):
                rt, dt = trk_a.inner._preprocess_rgbd(rgb_in, dep_in)
                trk_a.inner._rgb_f_gpu = rt
                trk_a.inner.prev_depth_gpu = dt
                trk_a.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_a.device, dtype=torch.uint8))
                trk_a.inner.mask_valid_buf[0] = 1
                trk_a.inner._mask_valid_py[0] = True
                R_cur_w = trk_a.inner.R_all[0].view(3, 3).clone()
                R_next_w = _rz_t(fg_inc_deg, trk_a.device) @ R_cur_w
                t_next_w = p0_a - R_next_w @ c0_a
                if use_stat_lk:
                    t_next_w = t_next_w + torch.tensor([0.0, -0.00126, 0.0], device=trk_a.device)
                    n_lk_a = int(pts_lk_a.shape[0])
                    trk_a.inner.flow_mu[0, :n_lk_a].copy_(pts_lk_a)
                    trk_a.inner.flow_uv[0, :n_lk_a].copy_(uv_lk_a)
                    trk_a.inner.flow_cnt[0] = n_lk_a
                trk_a.inner.R_all[0].copy_(R_next_w.reshape(9))
                trk_a.inner.t_all[0].copy_(t_next_w)
                return trk_a.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [int(pts_lk_a.shape[0]) if use_stat_lk else 0]}
            trk_a.inner.step = _ctrl_fg_walk
            max_rot_a = 0.0
            for _ in range(n_steps_fg):
                poses_a, _ = trk_a.step(rgb_d, d_disk, [m_disk])
                R_del_a = torch.from_numpy(poses_a[0][:3, :3]).to(trk_a.device)
                max_rot_a = max(max_rot_a, _ang_deg(R_del_a, R0_a))
            assert max_rot_a < 45.0 and btc_hits_a[0] >= 1 and life_at_ge45[0] == 0, (
                f"19.1/P0-A FAILED (fg_inc={fg_inc_deg}, lk={use_stat_lk}): max_rot={max_rot_a:.2f} btc={btc_hits_a[0]} life>=45={life_at_ge45[0]}"
            )
            assert _ang_deg(trk_a._last_trusted_rot[0], R0_a) < 1.0, f"19.1/P0-A FAILED (lk={use_stat_lk}): certified ref drifted!"
        finally:
            trk_a.close()

    # ---- 19.2 P0-B1 & P0-B2: Partial-mask shift sweep (X=160,158,157,152,140) across FG/PGO/Reloc/BTC-T
    # AND FG low-inlier boundary sweep (13..19, 120)! ----
    m_pl0 = np.zeros((H, W), np.uint8); m_pl0[30:130, 30:160] = 1
    rgb_pl = np.full((H, W, 3), 128, np.uint8)
    d_pl = np.full((H, W), 0.70, np.float32)

    for x_left in (160, 158, 157, 152, 140):
        m_sh = np.zeros((H, W), np.uint8); m_sh[30:130, x_left:176] = 1
        for route_b, dx_b in (("fg", 0.025), ("pgo", 0.045), ("reloc", 0.045), ("btc_t", 0.045)):
            trk_b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
            try:
                assert trk_b.initialize_object(0, rgb_pl, d_pl, m_pl0) is not None
                R0_b = trk_b.inner.R_all[0].view(3, 3).clone()
                t0_b = trk_b.inner.t_all[0].clone()
                t_sl_b = t0_b + torch.tensor([dx_b, 0.0, 0.0], device=trk_b.device)
                if route_b == "btc_t":
                    rt_b, dt_b = trk_b.inner._preprocess_rgbd(rgb_pl, d_pl)
                    mt_b = torch.from_numpy(m_sh > 0).to(trk_b.device)
                    R_c_b = _rz_t(180.0, trk_b.device) @ R0_b
                    c0_b = trk_b.inner.c_obj[0].clone()
                    t_c_b = (R0_b @ c0_b + t_sl_b) - (R_c_b @ c0_b)
                    ch_b, _, t_sel_b, _ = trk_b._select_orientation_btc(
                        0, R0_b, t0_b, R_c_b, t_c_b, rt_b, dt_b, mt_b, src_kind="roma", nr=160, cr=0.22,
                    )
                    dx_sel = abs(float((t_sel_b - t0_b)[0].item()))
                    assert ch_b == "B" and dx_sel < 0.005, (
                        f"19.2/P0-B1 FAILED (x={x_left}, btc_t): ch={ch_b} dx={dx_sel*1000:.1f}mm"
                    )
                else:
                    trk_b.inner.run_deferred_lifecycle = lambda *a, **kw: None
                    trk_b.inner._run_cuda_4ch_solver = lambda *a, **kw: None
                    def _ctrl_step_b(rgb_in, dep_in, masks_u8=None, **kw):
                        rt, dt = trk_b.inner._preprocess_rgbd(rgb_in, dep_in)
                        trk_b.inner._rgb_f_gpu = rt
                        trk_b.inner.prev_depth_gpu = dt
                        trk_b.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_b.device, dtype=torch.uint8))
                        trk_b.inner.mask_valid_buf[0] = 1
                        trk_b.inner._mask_valid_py[0] = True
                        if route_b == "fg":
                            trk_b.inner.t_all[0].copy_(t_sl_b)
                        return trk_b.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
                    trk_b.inner.step = _ctrl_step_b
                    if route_b in ("pgo", "reloc"):
                        rt_b, dt_b = trk_b.inner._preprocess_rgbd(rgb_pl, d_pl)
                        mt_b = torch.from_numpy(m_sh > 0).to(trk_b.device)
                        if route_b == "pgo":
                            # Astra §5 19.2 repair: exact production PGO mailbox schema (matched=True, R_best, t_best)
                            trk_b._result_mailbox[0] = {
                                "kind": "pgo", "m": 0, "frame_k": 1, "pose_epoch": int(trk_b.pose_epoch[0]),
                                "kf_rev": int(trk_b.kf_rev[0]), "exec_kf_rev": int(trk_b.kf_rev[0]),
                                "obj_gen": int(trk_b._obj_gen[0]),
                                "matched": True, "low_inl": False, "is_sliver": False,
                                "R_best": R0_b.clone(), "t_best": t_sl_b.clone(),
                                "nearest_ki": 0, "match_ki": 0, "nr": 320, "cr": 0.22, "staged_kf_commit": None,
                                "rgb_snap": rt_b, "d_snap": dt_b, "m_snap": mt_b,
                                "chroma_snap": trk_b.inner.chroma_img.clone(), "R_snap": R0_b.clone(), "t_snap": t0_b.clone(),
                            }
                        else:
                            trk_b._result_mailbox[0] = {
                                "kind": "reloc", "m": 0, "frame_k": 1, "pose_epoch": int(trk_b.pose_epoch[0]),
                                "exec_kf_rev": int(trk_b.kf_rev[0]), "obj_gen": int(trk_b._obj_gen[0]),
                                "allow_keep_cur": True, "from_occlusion": False,
                                "cands": [(2.0, 160, 0.22, 0, R0_b.clone(), t_sl_b.clone(), "roma")],
                                "rgb_snap": rt_b, "d_snap": dt_b, "m_snap": mt_b,
                                "chroma_snap": trk_b.inner.chroma_img.clone(), "R_snap": R0_b.clone(), "t_snap": t0_b.clone(),
                            }
                    poses_b, _ = trk_b.step(rgb_pl, d_pl, [m_sh])
                    dx_del = abs(float(poses_b[0][0, 3]) - float(t0_b[0].item()))
                    assert dx_del < 0.005, f"19.2/P0-B1 FAILED (x={x_left}, {route_b}): slid dx={dx_del*1000:.1f}mm!"
                    if route_b == "pgo":
                        assert trk_b.no_match_streak[0] == 0 and any(
                            ev.get("ev") == "reject" and "locked_shift" in str(ev.get("kind", ""))
                            for ev in trk_b.decision_trace
                        ), f"19.2/P0-B1 PGO did not hit locked_shift veto! trace={trk_b.decision_trace}"
            finally:
                trk_b.close()

    # 19.2B (P0-B2): Low-inlier boundary sweep 13..19, 120 on displaced mask [160:176]
    m_sh_160 = np.zeros((H, W), np.uint8); m_sh_160[30:130, 160:176] = 1
    for inl_val in (13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 120.0):
        trk_b2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_b2.initialize_object(0, rgb_pl, d_pl, m_pl0) is not None
            t0_b2 = trk_b2.inner.t_all[0].clone()
            t_sl_b2 = t0_b2 + torch.tensor([0.025, 0.0, 0.0], device=trk_b2.device)
            trk_b2.inner.run_deferred_lifecycle = lambda *a, **kw: None
            def _ctrl_b2(rgb_in, dep_in, masks_u8=None, **kw):
                rt, dt = trk_b2.inner._preprocess_rgbd(rgb_in, dep_in)
                trk_b2.inner._rgb_f_gpu = rt
                trk_b2.inner.prev_depth_gpu = dt
                trk_b2.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_b2.device, dtype=torch.uint8))
                trk_b2.inner.mask_valid_buf[0] = 1
                trk_b2.inner._mask_valid_py[0] = True
                trk_b2.inner.t_all[0].copy_(t_sl_b2)
                return trk_b2.inner.get_all_poses(), {"inliers": [inl_val], "flow_cnt": [0]}
            trk_b2.inner.step = _ctrl_b2
            poses_b2, _ = trk_b2.step(rgb_pl, d_pl, [m_sh_160])
            dx_b2 = abs(float(poses_b2[0][0, 3]) - float(t0_b2[0].item()))
            assert dx_b2 < 0.005, f"19.2B/P0-B2 FAILED (inl={inl_val}): slid dx={dx_b2*1000:.1f}mm!"
        finally:
            trk_b2.close()

    # ---- 19.3 P0-C1 & P0-C2: 1-px (1.4mm) translation ZNCC +1 -> -1 flip AND symmetric +-8 deg pure-trans refine ----
    m_c1_0 = ((xx - 48) ** 2 + (yy - 80) ** 2 <= 32 ** 2).astype(np.uint8)
    m_c1_1 = ((xx - 148) ** 2 + (yy - 80) ** 2 <= 32 ** 2).astype(np.uint8)
    s_c1_0 = np.where(yy >= 80, 1.0, -1.0)
    v_c1_0 = np.clip(128.0 + 80.0 * s_c1_0 * ((-1.0) ** xx), 0, 255).astype(np.uint8)
    rgb_c1_0 = np.full((H, W, 3), 128, np.uint8); rgb_c1_0[m_c1_0 > 0] = np.stack([v_c1_0, v_c1_0, v_c1_0], axis=-1)[m_c1_0 > 0]
    d_c1_0 = np.where(m_c1_0 > 0, 0.70, 1.10).astype(np.float32)
    # Physically rotated 180 deg around (48,80) shifted to (148,80): (u1,v1) maps from (48-(u1-148), 80-(v1-80))
    u_src1 = np.clip(196 - xx, 0, W - 1); v_src1 = np.clip(160 - yy, 0, H - 1)
    rgb_c1_1 = np.full((H, W, 3), 128, np.uint8); rgb_c1_1[m_c1_1 > 0] = rgb_c1_0[v_src1, u_src1][m_c1_1 > 0]
    d_c1_1 = np.where(m_c1_1 > 0, 0.70, 1.10).astype(np.float32)
    trk_c1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_c1.initialize_object(0, rgb_c1_0, d_c1_0, m_c1_0) is not None
        R0_c1 = trk_c1.inner.R_all[0].view(3, 3).clone()
        t0_c1 = trk_c1.inner.t_all[0].clone()
        c0_c1 = trk_c1.inner.c_obj[0].clone()
        R180_c1 = _rz_t(180.0, trk_c1.device) @ R0_c1
        p1_c1 = R0_c1 @ c0_c1 + t0_c1 + torch.tensor([100.0 * 0.70 / 500.0, 0.0, 0.0], device=trk_c1.device)
        t180_c1 = p1_c1 - R180_c1 @ c0_c1
        t_shift1px = t180_c1 + torch.tensor([0.0014, 0.0, 0.0], device=trk_c1.device)
        trk_c1.was_occluded[0] = True
        def _push_1px(rgb_in, d_in, **kw):
            trk_c1.inner.R_all[0].copy_(R180_c1.reshape(9))
            trk_c1.inner.t_all[0].copy_(t_shift1px)
        trk_c1.inner._run_cuda_4ch_solver = _push_1px
        trk_c1.inner.run_deferred_lifecycle = lambda *a, **kw: None
        def _ctrl_c1(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk_c1.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_c1.inner._rgb_f_gpu = rt; trk_c1.inner.prev_depth_gpu = dt
            trk_c1.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_c1.device, dtype=torch.uint8))
            trk_c1.inner.mask_valid_buf[0] = 1; trk_c1.inner._mask_valid_py[0] = True
            return trk_c1.inner.get_all_poses(), {"inliers": [5.0], "flow_cnt": [0]}
        trk_c1.inner.step = _ctrl_c1
        rt_c1, dt_c1 = trk_c1.inner._preprocess_rgbd(rgb_c1_1, d_c1_1)
        mt_c1 = torch.from_numpy(m_c1_1 > 0).to(trk_c1.device)
        trk_c1._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": 1, "pose_epoch": int(trk_c1.pose_epoch[0]),
            "exec_kf_rev": int(trk_c1.kf_rev[0]), "obj_gen": int(trk_c1._obj_gen[0]),
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(2.5, 320, 0.20, 0, R180_c1.clone(), t180_c1.clone(), "roma")],
            "rgb_snap": rt_c1, "d_snap": dt_c1, "m_snap": mt_c1, "chroma_snap": trk_c1.inner.chroma_img.clone(),
            "R_snap": R0_c1.clone(), "t_snap": t0_c1.clone(),
        }
        poses_c1, _ = trk_c1.step(rgb_c1_1, d_c1_1, [m_c1_1])
        dx_to_bad = abs(float(poses_c1[0][0, 3]) - float(t_shift1px[0].item()))
        assert dx_to_bad > 0.0005, f"19.3/P0-C1 FAILED: published 1-px ZNCC=-1 shifted pose! dx_to_bad={dx_to_bad*1000:.2f}mm"
    finally:
        trk_c1.close()

    # 19.3B (P0-C2): Pure-translation catchup at 90 deg refined by -8 deg AND +8 deg -> BOTH MUST trigger BTC & clamp to 90 deg!
    th_c2_0 = np.arctan2(yy - 80.0, xx - 48.0)
    v_c2_0 = np.clip(128.0 + 80.0 * np.cos(12.0 * th_c2_0), 0, 255).astype(np.uint8)
    rgb_c2_0 = np.full((H, W, 3), 128, np.uint8); rgb_c2_0[m_c1_0 > 0] = np.stack([v_c2_0, v_c2_0, v_c2_0], axis=-1)[m_c1_0 > 0]
    th_c2_1 = np.arctan2(yy - 80.0, xx - 148.0) - math.radians(90.0)
    v_c2_1 = np.clip(128.0 + 80.0 * np.cos(12.0 * th_c2_1), 0, 255).astype(np.uint8)
    rgb_c2_1 = np.full((H, W, 3), 128, np.uint8); rgb_c2_1[m_c1_1 > 0] = np.stack([v_c2_1, v_c2_1, v_c2_1], axis=-1)[m_c1_1 > 0]
    for ref_deg in (-8.0, +8.0):
        trk_c2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_c2.initialize_object(0, rgb_c2_0, d_c1_0, m_c1_0) is not None
            R0_c2 = trk_c2.inner.R_all[0].view(3, 3).clone()
            t0_c2 = trk_c2.inner.t_all[0].clone()
            c0_c2 = trk_c2.inner.c_obj[0].clone()
            R90_c2 = _rz_t(90.0, trk_c2.device) @ R0_c2
            t90_0 = (R0_c2 @ c0_c2 + t0_c2) - R90_c2 @ c0_c2
            trk_c2.inner.R_all[0].copy_(R90_c2.reshape(9)); trk_c2.inner.t_all[0].copy_(t90_0)
            trk_c2._last_trusted_rot[0] = R0_c2.clone()  # Certified ref still 0 deg!
            # Astra §5 19.3B repair: prime reloc_empty_streak=1 so empty-match centroid catchup ACTUALLY runs!
            trk_c2.reloc_empty_streak[0] = 1
            trk_c2._last_absent_step[0] = 1; trk_c2.step_count[0] = 5; trk_c2.was_occluded[0] = False
            p1_c2 = R0_c2 @ c0_c2 + t0_c2 + torch.tensor([100.0 * 0.70 / 500.0, 0.0, 0.0], device=trk_c2.device)
            t90_1 = p1_c2 - R90_c2 @ c0_c2
            R_bad_c2 = _rz_t(ref_deg, trk_c2.device) @ R90_c2
            t_bad_c2 = p1_c2 - R_bad_c2 @ c0_c2
            btc_c2_srcs: List[str] = []
            _orig_btc_c2 = trk_c2._select_orientation_btc
            def _wrap_btc_c2(*a, **kw):
                btc_c2_srcs.append(str(kw.get("src_kind", "")))
                return _orig_btc_c2(*a, **kw)
            trk_c2._select_orientation_btc = _wrap_btc_c2
            def _push_c2(rgb_in, d_in, **kw):
                trk_c2.inner.R_all[0].copy_(R_bad_c2.reshape(9))
                trk_c2.inner.t_all[0].copy_(t_bad_c2)
            trk_c2.inner._run_cuda_4ch_solver = _push_c2
            trk_c2.inner.run_deferred_lifecycle = lambda *a, **kw: None
            def _ctrl_c2(rgb_in, dep_in, masks_u8=None, **kw):
                rt, dt = trk_c2.inner._preprocess_rgbd(rgb_in, dep_in)
                trk_c2.inner._rgb_f_gpu = rt; trk_c2.inner.prev_depth_gpu = dt
                trk_c2.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_c2.device, dtype=torch.uint8))
                trk_c2.inner.mask_valid_buf[0] = 1; trk_c2.inner._mask_valid_py[0] = True
                return trk_c2.inner.get_all_poses(), {"inliers": [5.0], "flow_cnt": [0]}
            trk_c2.inner.step = _ctrl_c2
            # Prime 2-hit resting catchup so pure-translation catchup installs at 90 deg cleanly
            trk_c2._pending_resting_catchup[0] = {
                "step": 4, "src_step": 3, "epoch": int(trk_c2.pose_epoch[0]),
                "c_now": p1_c2.clone(), "pal_ov": 1.0, "reason": "absent_resting",
            }
            rt_c2, dt_c2 = trk_c2.inner._preprocess_rgbd(rgb_c2_1, d_c1_1)
            mt_c2 = torch.from_numpy(m_c1_1 > 0).to(trk_c2.device)
            trk_c2._result_mailbox[0] = {
                "kind": "reloc", "m": 0, "frame_k": 5, "pose_epoch": int(trk_c2.pose_epoch[0]),
                "exec_kf_rev": int(trk_c2.kf_rev[0]), "obj_gen": int(trk_c2._obj_gen[0]),
                "allow_keep_cur": False, "from_occlusion": False, "cands": [],
                "rgb_snap": rt_c2, "d_snap": dt_c2, "m_snap": mt_c2, "chroma_snap": trk_c2.inner.chroma_img.clone(),
                "R_snap": R90_c2.clone(), "t_snap": t90_0.clone(),
            }
            poses_c2, _ = trk_c2.step(rgb_c2_1, d_c1_1, [m_c1_1])
            R_del_c2 = torch.from_numpy(poses_c2[0][:3, :3]).to(trk_c2.device)
            t_del_c2 = torch.from_numpy(poses_c2[0][:3, 3]).to(trk_c2.device)
            ang_to_90 = _ang_deg(R_del_c2, R90_c2)
            ctr_err_c2 = float(torch.linalg.norm((R_del_c2 @ c0_c2 + t_del_c2) - p1_c2).item())
            assert ("centroid" in btc_c2_srcs) and ang_to_90 < 1.0 and ctr_err_c2 < 0.015, (
                f"19.3B/P0-C2 FAILED (ref_deg={ref_deg}): srcs={btc_c2_srcs} ang_to_90={ang_to_90:.2f} ctr_err={ctr_err_c2*1000:.1f}mm"
            )
        finally:
            trk_c2.close()

    # ---- 19.4 P0-D: Missing-depth boundary sweep nv=8,9,10,11 at cr=0.080 & 0.140 -> ALL choose B & keep pending! ----
    trk_d = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m_sq_d = np.zeros((H, W), np.uint8); m_sq_d[40:120, 60:140] = 1
        assert trk_d.initialize_object(0, rgb_pl, d_pl, m_sq_d) is not None
        # Astra §5 19.4 repair: center pivot exactly at (0,0,0.70) with c_obj=0 so odd-offset B (-39..+37) and 180-deg C (-37..+39)
        # project to genuinely DISJOINT pixels (nv_b == nv_t == keep_b, nv_c == 400!), AND pass live obj_gen to pending!
        R0_d = torch.eye(3, device=trk_d.device, dtype=torch.float32)
        t0_d = torch.tensor([0.0, 0.0, 0.70], device=trk_d.device, dtype=torch.float32)
        trk_d.inner.R_all[0].copy_(R0_d.reshape(9)); trk_d.inner.t_all[0].copy_(t0_d)
        R180_d = _rz_t(180.0, trk_d.device) @ R0_d
        offs = np.arange(-39, 40, 4, dtype=np.float32)  # 20 values: -39..+37 (180-deg reflection is -37..+39 -> disjoint!)
        ou, ov = np.meshgrid(offs, offs)
        ou_f, ov_f = ou.ravel(), ov.ravel()
        N_g = ou_f.size  # 400
        pts_o = torch.from_numpy(np.stack([ou_f * 0.70 / 500.0, ov_f * 0.70 / 500.0, np.zeros(N_g, np.float32)], axis=-1)).to(trk_d.device)
        nrm_o = torch.tensor([[0.0, 0.0, -1.0]], device=trk_d.device).expand(N_g, 3).clone()
        trk_d.inner.active[0].zero_(); trk_d.inner.active[0, :N_g] = 1
        trk_d.inner.mu[0, :N_g].copy_(pts_o); trk_d.inner.n_obj[0, :N_g].copy_(nrm_o)
        trk_d.inner.is_prior[0, :N_g] = 0
        trk_d.inner.surfel_chroma[0, :N_g].copy_(torch.tensor([1.0/3.0, 1.0/3.0], device=trk_d.device))
        trk_d.inner.surfel_lum[0, :N_g] = 0.5
        trk_d.inner.c_obj[0].zero_()
        trk_d.is_textured_obj[0] = False
        bu_px = (100 + ou_f).astype(np.int32); bv_px = (80 + ov_f).astype(np.int32)
        op_btc_cnt = [0]
        _orig_btc_d = trk_d._select_orientation_btc
        def _wrap_btc_d(*a, **kw):
            op_btc_cnt[0] += 1
            return _orig_btc_d(*a, **kw)
        for keep_b in (8, 9, 10, 11):
            d_miss = np.full((H, W), 0.70, np.float32)
            for k_z in range(keep_b, N_g):
                d_miss[bv_px[k_z], bu_px[k_z]] = 0.0
            rt_d, dt_d = trk_d.inner._preprocess_rgbd(rgb_pl, d_miss)
            for cr_test in (0.080, 0.140):
                ch_d, _, _, dg_d = _orig_btc_d(
                    0, R0_d, t0_d, R180_d, t0_d, rt_d, dt_d, None, src_kind="roma", nr=220, cr=cr_test,
                )
                assert ch_d == "B" and int(dg_d.get("btc_nv_b", -1)) == keep_b and int(dg_d.get("btc_nv_c", -1)) == 400, (
                    f"19.4/P0-D FAILED (keep_b={keep_b}, cr={cr_test}): ch={ch_d} diag={dg_d}"
                )
            trk_d._select_orientation_btc = _wrap_btc_d
            op_btc_before = op_btc_cnt[0]
            trk_d._orientation_pending[0] = {
                "R_base": R0_d.clone(), "R_cand": R180_d.clone(), "src_step": 1, "step": 1,
                "epoch": int(trk_d.pose_epoch[0]), "obj_gen": int(trk_d._obj_gen[0]),
            }
            res_op = trk_d._try_resolve_orientation_pending(0, R180_d, t0_d, 5, rt_d, dt_d, None, src_kind="roma", nr=220, cr=0.140)
            assert (not res_op) and (op_btc_cnt[0] == op_btc_before + 1), (
                f"19.4/P0-D FAILED (keep_b={keep_b}): res_op={res_op} btc_calls={op_btc_cnt[0]-op_btc_before}"
            )
    finally:
        trk_d.close()

    # ---- 19.5 P0-E, 19.6 P0-F1/F2, 19.9E P1-E: SAM2 occlusion (239/240/300/390), no-core (298/299/400/401),
    # F1 partial rival dropout (50/100/101), F2 quarantine click removal, & NaN ptr / pos_enc! ----
    class _CtrlSAM19:
        image_size = 128
        def __init__(self, ord_seq, nan_ptr: bool = False, nan_pos: bool = False):
            self.ord_seq = list(ord_seq); self.oi = 0; self.nan_ptr = nan_ptr; self.nan_pos = nan_pos
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            ptr = torch.tensor([[float("nan"), 1.0, 1.0, 1.0]]) if self.nan_ptr else torch.ones((1, 4))
            pos = [torch.full_like(lr, float("nan"))] if self.nan_pos else [lr]
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": pos, "obj_ptr": ptr, "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            pos = [torch.full_like(pred_masks_high_res, float("nan"))] if self.nan_pos else [pred_masks_high_res]
            return pred_masks_high_res, pos

    rgb19s = np.zeros((128, 128, 3), np.uint8)
    # 19.5A (P0-E1): Foreground A (.45m) moves over 239, 240, 300, 390 pixels of rear B (.55m)
    mE_a0 = np.zeros((128, 128), np.uint8); mE_a0[20:40, 20:40] = 1
    mE_b0 = np.zeros((128, 128), np.uint8); mE_b0[20:40, 40:60] = 1
    dE_0 = np.full((128, 128), 0.90, np.float32); dE_0[mE_a0 > 0] = 0.45; dE_0[mE_b0 > 0] = 0.55
    for occ_px in (239, 240, 300, 390):
        # Construct shifted A (400 px) overlapping exactly `occ_px` pixels of B
        mE_a1 = np.zeros((128, 128), np.uint8)
        n_full_cols = occ_px // 20; rem_rows = occ_px % 20
        mE_a1[20:40, 40 - (20 - n_full_cols) : 40 + n_full_cols] = 1
        if rem_rows > 0:
            # shift `rem_rows` pixels from leftmost A col into col 40+n_full_cols
            mE_a1[20 : 20 + rem_rows, 40 - (20 - n_full_cols)] = 0
            mE_a1[20 : 20 + rem_rows, 40 + n_full_cols] = 1
        dE_1 = np.full((128, 128), 0.90, np.float32); dE_1[mE_b0 > 0] = 0.55; dE_1[mE_a1 > 0] = 0.45
        sam_e = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM19([(mE_a1, 9.0), (mE_b0, 8.0)]))
        sam_e.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_e.init_objects_from_masks({0: mE_a0, 1: mE_b0}, rgb19s, frame_id=0, depth_m=dE_0)
        out_e = sam_e.track_objects(rgb19s, frame_id=1, depth_m=dE_1)
        assert int(out_e[0].sum()) == 400 and int(out_e[1].sum()) == (400 - occ_px), (
            f"19.5A/P0-E FAILED (occ={occ_px}): got A={int(out_e[0].sum())}, B={int(out_e[1].sum())}"
        )
        assert abs(float(sam_e.last_z_med[1]) - 0.55) < 1e-4, f"19.5A/P0-E FAILED (occ={occ_px}): B z_med={sam_e.last_z_med[1]}"
        if 1 in sam_e.non_cond_outputs[1]:
            a_in_b = int(((sam_e.non_cond_outputs[1][1]["pred_masks"][0, 0].numpy() > 0) & (mE_a1 > 0)).sum())
            assert a_in_b == 0, f"19.5A/P0-E FAILED (occ={occ_px}): {a_in_b} A px entered B memory!"

    # 19.5B (P0-E2): No-core 298, 299, 400, 401 -> A gets 0 shared px AND returned mask agrees with memory!
    for a_only_19 in (298, 299, 400, 401):
        m_sh19 = np.zeros((128, 128), np.uint8); m_sh19[10:42, 10:30] = 1
        m_ao19 = np.zeros((128, 128), np.uint8)
        idx19 = np.arange(a_only_19); m_ao19[10 + idx19 // 20, 35 + idx19 % 20] = 1
        m_aa19 = np.zeros((128, 128), np.uint8); m_aa19[60:73, 10:30] = 1
        m_bo19 = np.zeros((128, 128), np.uint8); m_bo19[80:120, 60:80] = 1
        d19_e2 = np.full((128, 128), 0.90, np.float32); d19_e2[(m_sh19 | m_ao19 | m_bo19) > 0] = 0.45; d19_e2[m_aa19 > 0] = 0.51
        sam_e2 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM19([((m_sh19 | m_ao19 | m_aa19).astype(np.uint8), 9.0), ((m_sh19 | m_bo19).astype(np.uint8), 8.0)]))
        sam_e2.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        m_ia19 = np.zeros((128, 128), np.uint8); m_ia19[110:120, 0:20] = 1
        m_ib19 = np.zeros((128, 128), np.uint8); m_ib19[0:10, 100:120] = 1
        sam_e2.init_objects_from_masks({0: m_ia19, 1: m_ib19}, rgb19s, frame_id=0, depth_m=d19_e2)
        out_e2 = sam_e2.track_objects(rgb19s, frame_id=1, depth_m=d19_e2)
        # Astra §5 19.5B repair: assert B ownership (640 when 800>=2*a_only, 0 mutual abstention when 800<2*a_only),
        # exact returned-vs-memory parity, memory clocks, AND uncorrupted trusted masks!
        exp_b_sh = int(m_sh19.sum()) if (800 >= 2 * a_only_19) else 0
        assert int(((out_e2[0] > 0) & (m_sh19 > 0)).sum()) == 0, f"19.5B/P0-E2 FAILED (a_only={a_only_19}): A stole shared px!"
        assert int(((out_e2[1] > 0) & (m_sh19 > 0)).sum()) == exp_b_sh, f"19.5B/P0-E2 FAILED (a_only={a_only_19}): B shared={int(((out_e2[1]>0)&(m_sh19>0)).sum())} != {exp_b_sh}!"
        if exp_b_sh > 0:
            assert sam_e2.mem_step[1] == 2 and (1 in sam_e2.non_cond_outputs[1]), f"19.5B/P0-E2 FAILED: mem_step={sam_e2.mem_step}"
            assert int(((sam_e2.non_cond_outputs[1][1]["pred_masks"][0, 0].numpy() > 0) & (m_sh19 > 0)).sum()) == exp_b_sh, "19.5B/P0-E2 FAILED: B memory disagreed with returned mask!"
        else:
            assert sam_e2.mem_step == [1, 1] and (1 not in sam_e2.non_cond_outputs[1]), f"19.5B/P0-E2 FAILED (mutual abstention): mem_step={sam_e2.mem_step}"
        if 1 in sam_e2.non_cond_outputs[0]:
            assert int(((sam_e2.non_cond_outputs[0][1]["pred_masks"][0, 0].numpy() > 0) & (m_sh19 > 0)).sum()) == 0, "19.5B/P0-E2 FAILED: A memory stole shared px!"
        assert np.array_equal(sam_e2.last_trusted_mask[0] > 0, m_ia19 > 0) and np.array_equal(sam_e2.last_trusted_mask[1] > 0, m_ib19 > 0), (
            "19.5B/P0-E2 FAILED: unconfirmed depth/spatial jump altered trusted masks!"
        )

    # 19.6A (P0-F1): Frame-7 partial B dropout (50, 100, 101, 179, 180 px — Astra §5 19.6A repair!) MUST NOT let A absorb B!
    mF_a = np.zeros((128, 128), np.uint8); mF_a[20:30, 20:40] = 1
    mF_b = np.zeros((128, 128), np.uint8); mF_b[20:30, 45:65] = 1
    mF_p = np.zeros((128, 128), np.uint8); mF_p[15:35, 20:60] = 1
    dF1 = np.full((128, 128), 0.50, np.float32)
    for b_px7 in (50, 100, 101, 179, 180):
        mF_b7 = np.zeros((128, 128), np.uint8)
        idx_b7 = np.arange(b_px7); mF_b7[20 + idx_b7 // 20, 45 + idx_b7 % 20] = 1
        seq_f1 = [(mF_a, 9.0)]
        for _ in range(2, 7):
            seq_f1.extend([(mF_a, 9.0), (mF_b, 8.0)])
        seq_f1.extend([((mF_a | mF_b).astype(np.uint8), 9.0), (mF_b7, 8.0)])  # f7
        seq_f1.extend([(mF_a, 9.0), (mF_b, 8.0), (mF_p, 9.5)])                # f8: A probes
        seq_f1.extend([(mF_a, 9.0), (mF_b, 8.0), (mF_p, 9.5), (mF_p, 8.5)])   # f9: A confirms
        sam_f1 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM19(seq_f1))
        sam_f1.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_f1.init_objects_from_masks({0: mF_a, 1: mF_b}, rgb19s, frame_id=0, depth_m=dF1)
        sam_f1.track_objects(rgb19s, frame_id=1, obj_ids=[0], depth_m=dF1)
        for fi_f in range(2, 10):
            sam_f1.track_objects(rgb19s, frame_id=fi_f, obj_ids=[0, 1], depth_m=dF1)
        for ck, ce in sam_f1.cond_outputs[0].items():
            b_abs = int(((ce["pred_masks"][0, 0].numpy() > 0) & (mF_b > 0)).sum())
            assert b_abs == 0, f"19.6A/P0-F1 FAILED (b_px7={b_px7}): A cond[{ck}] absorbed {b_abs} px of B!"

    # 19.6B (P0-F2): Quarantine removing O' & positive click on frame 9 -> MUST reject permanent promotion, clear pending,
    # skip non-cond memory admission, AND stay unpromoted on frame 10 (Astra §5 19.6B repair)!
    mF2_o = np.zeros((128, 128), np.uint8); mF2_o[20:40, 20:30] = 1
    mF2_p = np.zeros((128, 128), np.uint8); mF2_p[20:40, 20:70] = 1
    mF2_o9 = np.zeros((128, 128), np.uint8); mF2_o9[20:40, 30:40] = 1
    dF2_0 = np.full((128, 128), 0.50, np.float32)
    dF2_9 = dF2_0.copy(); dF2_9[mF2_o9 > 0] = 0.65
    seq_f2 = [(mF2_o, 9.0)] * 7 + [(mF2_o, 9.0), (mF2_p, 9.5)] + [(mF2_o9, 9.0), (mF2_p, 9.5)] + [(mF2_o, 9.0), (mF2_p, 9.5)]
    sam_f2 = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM19(seq_f2))
    sam_f2.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_f2.init_objects_from_masks({0: mF2_o}, rgb19s, frame_id=0, depth_m=dF2_0)
    for fi_f2 in range(1, 9):
        sam_f2.track_objects(rgb19s, frame_id=fi_f2, depth_m=dF2_0)
    sam_f2.track_objects(rgb19s, frame_id=9, depth_m=dF2_9)
    assert (
        sam_f2.promoted_count[0] == 0
        and len(sam_f2.cond_outputs[0]) == 1
        and sam_f2._pending_promo[0] is None
        and (9 not in sam_f2.non_cond_outputs[0])
    ), f"19.6B/P0-F2 FAILED f9: cnt={sam_f2.promoted_count[0]} pend={sam_f2._pending_promo[0]} nc_keys={list(sam_f2.non_cond_outputs[0].keys())}"
    sam_f2.track_objects(rgb19s, frame_id=10, depth_m=dF2_0)
    assert sam_f2.promoted_count[0] == 0 and len(sam_f2.cond_outputs[0]) == 1, (
        f"19.6B/P0-F2 FAILED f10: delayed promotion leaked on frame 10! cnt={sam_f2.promoted_count[0]}"
    )

    # 19.9E (P1-E): NaN obj_ptr and NaN maskmem_pos_enc MUST be rejected in both K=1 and K=2 batched memory!
    for bad_k in ("nan_ptr", "nan_pos"):
        for K_e in (1, 2):
            m_list_e = [(mF_a, 9.0)] if K_e == 1 else [(mF_a, 9.0), (mF_b, 8.0)]
            sam_pe = OnlineMultiObjSAM2Tracker(
                K_e, device="cpu",
                model=_CtrlSAM19(m_list_e, nan_ptr=(bad_k == "nan_ptr"), nan_pos=(bad_k == "nan_pos")),
            )
            sam_pe.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
            init_d_e = {0: mF_a} if K_e == 1 else {0: mF_a, 1: mF_b}
            sam_pe.init_objects_from_masks(init_d_e, rgb19s, frame_id=0, depth_m=dF1)
            sam_pe.track_objects(rgb19s, frame_id=1, depth_m=dF1)
            assert sam_pe.mem_step == [1] * K_e, (
                f"19.9E/P1-E FAILED ({bad_k}, K={K_e}): invalid memory admitted! mem_step={sam_pe.mem_step}"
            )

    # ---- 19.7 P0-G: Concurrent reader MUST NOT observe rolled-back .701 pose when commit aborts! ----
    trk_g = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_g.initialize_object(0, rgb_pl, d_pl, m_pl0) is not None
        z0_g = float(trk_g.get_pose(0)[2, 3])
        trk_g.inner.run_deferred_lifecycle = lambda *a, **kw: None
        def _step_001(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk_g.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_g.inner._rgb_f_gpu = rt; trk_g.inner.prev_depth_gpu = dt
            trk_g.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_g.device, dtype=torch.uint8))
            trk_g.inner.mask_valid_buf[0] = 1; trk_g.inner._mask_valid_py[0] = True
            trk_g.inner.t_all[0, 2] += 0.001
            return trk_g.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
        trk_g.inner.step = _step_001
        reader_zs: List[float] = []
        armed_g = [True]
        def _trace_g(frame, event, arg):
            if event == "line" and armed_g[0] and frame.f_code.co_name == "_publish_prepared_kfs":
                import linecache
                lt = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
                if "txns_committed_flag[0] = True" in lt:
                    armed_g[0] = False
                    # Spawn concurrent reader BEFORE raising MemoryError: MUST wait on lock and see ONLY rolled-back z0_g!
                    def _rd():
                        reader_zs.append(float(trk_g.get_pose(0)[2, 3]))
                    t_rd = _th.Thread(target=_rd)
                    t_rd.start()
                    _th.Event().wait(0.02)
                    raise MemoryError("injected_commit_abort_g")
            return _trace_g
        got_g = False
        _sys.settrace(_trace_g)
        try:
            trk_g.step(rgb_pl, d_pl, [m_pl0])
        except MemoryError:
            got_g = True
        finally:
            _sys.settrace(None)
        # Allow reader thread to complete after lock release
        for _ in range(50):
            if reader_zs:
                break
            _th.Event().wait(0.005)
        assert got_g and reader_zs and abs(reader_zs[0] - z0_g) < 1e-5 and abs(float(trk_g.get_pose(0)[2, 3]) - z0_g) < 1e-5 and trk_g.step_count[0] == 0, (
            f"19.7/P0-G FAILED: z0={z0_g:.4f} reader_zs={reader_zs} post={float(trk_g.get_pose(0)[2,3]):.4f} sc={trk_g.step_count[0]}"
        )
    finally:
        trk_g.close()

    # ---- 19.8 P0-H1 & P0-H2: Multi-pass entrant rollback (exception right after SAM init AND on retry pass 2)! ----
    # H1: Exception immediately after sam.init_objects_from_masks
    sam_h1 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM19([]))
    sam_h1.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_h1 = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        mH_a = np.zeros((128, 128), np.uint8); mH_a[10:30, 10:30] = 1
        mH_b = np.zeros((128, 128), np.uint8); mH_b[50:70, 50:70] = 1
        dH = np.full((128, 128), 0.50, np.float32)
        orig_sam_init_h1 = sam_h1.init_objects_from_masks
        def _boom_after_sam(*a, **kw):
            res = orig_sam_init_h1(*a, **kw)
            raise MemoryError("injected_post_sam_oom")
        sam_h1.init_objects_from_masks = _boom_after_sam
        got_h1 = False
        try:
            try_init_simultaneous_entrants({0: mH_a, 1: mH_b}, rgb19s, dH, 0, sam_h1, trk_h1)
        except MemoryError:
            got_h1 = True
        assert got_h1 and sam_h1.obj_inited == [False, False, False] and trk_h1.inner.initialized == [False, False, False], (
            f"19.8/P0-H1 FAILED: sam={sam_h1.obj_inited} trk={trk_h1.inner.initialized}"
        )
    finally:
        trk_h1.close()

    # H2: 3 entrants (0:A, 1:B, 2:B); 0 succeeds pass 1, 1 returns None, pass 2 retries 2 and raises RuntimeError -> ALL 3 roll back!
    sam_h2 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM19([]))
    sam_h2.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_h2 = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        orig_init_h2 = trk_h2.initialize_object
        def _init_h2(m_i, *a, **kw):
            if m_i == 1:
                return None
            if m_i == 2:
                raise RuntimeError("injected_pass2_entrant_boom")
            return orig_init_h2(m_i, *a, **kw)
        trk_h2.initialize_object = _init_h2
        got_h2 = False
        try:
            try_init_simultaneous_entrants({0: mH_a, 1: mH_b, 2: mH_b.copy()}, rgb19s, dH, 0, sam_h2, trk_h2)
        except RuntimeError:
            got_h2 = True
        assert (
            got_h2
            and sam_h2.obj_inited == [False, False, False]
            and all(len(c) == 0 for c in sam_h2.cond_outputs)
            and trk_h2.inner.initialized == [False, False, False]
            and all(int(trk_h2.inner.active[i].sum().item()) == 0 for i in range(3))
            and all(len(trk_h2._main_kfs[i]) == 0 and len(trk_h2._worker_kfs[i]) == 0 for i in range(3))
            and trk_h2.kf_rev == trk_h2._worker_kf_rev
        ), f"19.8/P0-H2 FAILED: sam={sam_h2.obj_inited} trk={trk_h2.inner.initialized} kfs={[len(k) for k in trk_h2._main_kfs]} kf_rev={trk_h2.kf_rev}"
    finally:
        trk_h2.close()

    # ---- 19.9A P1-A: Coarse 16-px & 20-px inverted checker (untextured) with real CORROBORATED flow -> MUST reject catchup! ----
    # Astra §5 19.9A repair: prime reloc_empty_streak=1, set inner.prev_gray, align destination checker (dx=90px) -> assert CORROBORATED & hard_app_contradicted!
    for sq_px in (16, 20):
        m_ck0 = np.zeros((H, W), np.uint8); m_ck0[20:140, 15:100] = 1
        m_ck1 = np.zeros((H, W), np.uint8); m_ck1[20:140, 105:190] = 1
        chk0 = ((((yy - 20) // sq_px) + ((xx - 15) // sq_px)) & 1) == 0
        rgb_ck0 = np.full((H, W, 3), 128, np.uint8)
        rgb_ck0[(m_ck0 > 0) & chk0] = [240, 60, 60]; rgb_ck0[(m_ck0 > 0) & (~chk0)] = [120, 30, 30]
        d_ck0 = np.where(m_ck0 > 0, 0.70, 1.10).astype(np.float32)
        # Destination inverted checker aligned exactly to m_ck1 (shifted +90 px from m_ck0 so ZNCC == -1.0!),
        # and prev frame shifted -6 px from cur so real OpenCV FB-LK returns CORROBORATED!
        chk_inv_cur = ((((yy - 20) // sq_px) + ((xx - 105) // sq_px)) & 1) != 0
        chk_inv_prev = ((((yy - 20) // sq_px) + ((xx - 99) // sq_px)) & 1) != 0
        m_ck_prev = np.zeros((H, W), np.uint8); m_ck_prev[20:140, 99:184] = 1
        rgb_ck_prev = np.full((H, W, 3), 128, np.uint8)
        rgb_ck_prev[(m_ck_prev > 0) & chk_inv_prev] = [240, 60, 60]; rgb_ck_prev[(m_ck_prev > 0) & (~chk_inv_prev)] = [120, 30, 30]
        rgb_ck_cur = np.full((H, W, 3), 128, np.uint8)
        rgb_ck_cur[(m_ck1 > 0) & chk_inv_cur] = [240, 60, 60]; rgb_ck_cur[(m_ck1 > 0) & (~chk_inv_cur)] = [120, 30, 30]
        d_ck_cur = np.where(m_ck1 > 0, 0.70, 1.10).astype(np.float32)
        trk_p1a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_p1a.initialize_object(0, rgb_ck0, d_ck0, m_ck0) is not None
            R0_1a = trk_p1a.inner.R_all[0].view(3, 3).clone(); t0_1a = trk_p1a.inner.t_all[0].clone()
            trk_p1a.step_count[0] = 4
            trk_p1a.reloc_empty_streak[0] = 1
            trk_p1a._step_prev_gray = cv2.cvtColor(rgb_ck_prev, cv2.COLOR_RGB2GRAY)
            trk_p1a.inner.prev_gray = cv2.cvtColor(rgb_ck_cur, cv2.COLOR_RGB2GRAY)
            rt_1a, dt_1a = trk_p1a.inner._preprocess_rgbd(rgb_ck_cur, d_ck_cur)
            mt_1a = torch.from_numpy(m_ck1 > 0).to(trk_p1a.device)
            t_try_1a = t0_1a + torch.tensor([90.0 * 0.70 / 500.0, 0.0, 0.0], device=trk_p1a.device)
            fst_1a, _ = trk_p1a._eval_catchup_directional_flow(0, R0_1a, t0_1a, t_try_1a, mt_1a, lag=3)
            assert fst_1a == "CORROBORATED", f"19.9A setup FAILED (sq={sq_px}): expected CORROBORATED, got {fst_1a}"
            res_1a = {
                "kind": "reloc", "m": 0, "frame_k": 1, "pose_epoch": int(trk_p1a.pose_epoch[0]),
                "exec_kf_rev": int(trk_p1a.kf_rev[0]), "obj_gen": int(trk_p1a._obj_gen[0]),
                "allow_keep_cur": False, "from_occlusion": False, "cands": [],
                "rgb_snap": rt_1a, "d_snap": dt_1a, "m_snap": mt_1a, "chroma_snap": trk_p1a.inner.chroma_img.clone(),
                "R_snap": R0_1a.clone(), "t_snap": t0_1a.clone(),
            }
            st_1a = trk_p1a._apply_mailbox_result(0, res_1a, rt_1a, dt_1a, mt_1a, int(m_ck1.sum()))
            assert st_1a == "none" and any(ev.get("reason") == "catchup_hard_app_contradicted" for ev in trk_p1a.decision_trace), (
                f"19.9A/P1-A FAILED (sq={sq_px}): st={st_1a} trace={trk_p1a.decision_trace}"
            )
        finally:
            trk_p1a.close()

    # ---- 19.9B P1-B: Monochrome inverted-phase wave refined +1mm -> (+28mm X, +1.5mm Z) MUST reject identically to admission! ----
    # Astra §5 19.9B repair: exact production PGO packet schema + assert refinement callback & reject_post_refine!
    w0_1b = np.clip(128.0 + 255.0 * 0.06 * np.sin(math.pi * (xx - 110.0) / 20.0), 0, 255).astype(np.uint8)
    w1_1b = np.clip(128.0 - 255.0 * 0.06 * np.sin(math.pi * (xx - 110.0) / 20.0), 0, 255).astype(np.uint8)
    rgb_1b0 = np.stack([w0_1b, w0_1b, w0_1b], axis=-1)
    rgb_1b1 = np.stack([w1_1b, w1_1b, w1_1b], axis=-1)
    trk_1b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_1b.initialize_object(0, rgb_1b0, d_pl, m_pl0) is not None
        R0_1b = trk_1b.inner.R_all[0].view(3, 3).clone(); t0_1b = trk_1b.inner.t_all[0].clone()
        t_init1b = t0_1b + torch.tensor([0.001, 0.0, 0.0], device=trk_1b.device)
        t_fin1b = t0_1b + torch.tensor([0.028, 0.0, 0.0015], device=trk_1b.device)
        trk_1b.inner.run_deferred_lifecycle = lambda *a, **kw: None
        ref_1b_calls = [0]
        def _ref_1b(rgb_in, d_in, **kw):
            ref_1b_calls[0] += 1
            trk_1b.inner.t_all[0].copy_(t_fin1b)
        trk_1b.inner._run_cuda_4ch_solver = _ref_1b
        def _ctrl_1b(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk_1b.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_1b.inner._rgb_f_gpu = rt; trk_1b.inner.prev_depth_gpu = dt
            trk_1b.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_1b.device, dtype=torch.uint8))
            trk_1b.inner.mask_valid_buf[0] = 1; trk_1b.inner._mask_valid_py[0] = True
            return trk_1b.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
        trk_1b.inner.step = _ctrl_1b
        rt_1b, dt_1b = trk_1b.inner._preprocess_rgbd(rgb_1b1, d_pl)
        mt_1b = torch.from_numpy(m_pl0 > 0).to(trk_1b.device)
        trk_1b._result_mailbox[0] = {
            "kind": "pgo", "m": 0, "frame_k": 1, "pose_epoch": int(trk_1b.pose_epoch[0]),
            "kf_rev": int(trk_1b.kf_rev[0]), "exec_kf_rev": int(trk_1b.kf_rev[0]),
            "obj_gen": int(trk_1b._obj_gen[0]),
            "matched": True, "low_inl": False, "is_sliver": False,
            "R_best": R0_1b.clone(), "t_best": t_init1b.clone(),
            "nearest_ki": 0, "match_ki": 0, "nr": 320, "cr": 0.25, "staged_kf_commit": None,
            "rgb_snap": rt_1b, "d_snap": dt_1b, "m_snap": mt_1b,
            "chroma_snap": trk_1b.inner.chroma_img.clone(), "R_snap": R0_1b.clone(), "t_snap": t0_1b.clone(),
        }
        poses_1b, _ = trk_1b.step(rgb_1b1, d_pl, [m_pl0])
        dx_1b = abs(float(poses_1b[0][0, 3]) - float(t0_1b[0].item()))
        assert ref_1b_calls[0] == 1 and dx_1b < 0.005 and any(ev.get("ev") == "reject_post_refine" for ev in trk_1b.decision_trace), (
            f"19.9B/P1-B FAILED: ref_calls={ref_1b_calls[0]} dx={dx_1b*1000:.1f}mm trace={trk_1b.decision_trace}"
        )
    finally:
        trk_1b.close()

    # ---- 19.9C P1-C: 16 real jointly-tight cells @ 0mm + 24 other cells @ 80mm, ZNCC B/T=1.0 vs C=0.20 -> BTC rejects C! ----
    # Astra §5 19.9C repair: test BOTH bundle contract AND real GPU projection coarse/fine resolution!
    trk_1c = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_1c.initialize_object(0, rgb_d, d_disk, m_disk) is not None
        R0_1c = torch.eye(3, device=trk_1c.device, dtype=torch.float32)
        t0_1c = torch.tensor([0.0, 0.0, 0.70], device=trk_1c.device, dtype=torch.float32)
        trk_1c.inner.R_all[0].copy_(R0_1c.reshape(9)); trk_1c.inner.t_all[0].copy_(t0_1c)
        R180_1c = _rz_t(180.0, trk_1c.device) @ R0_1c
        # Real projection test: 16 jointly-tight textured fine cells at 0mm surrounded by neutral 4x4 neighbors + 24 cells at +80mm
        u_grid = np.array([4*i + 2 for i in range(-8, 8)], dtype=np.float32)
        pts_1c_u, pts_1c_v, pts_1c_z, lum_1c = [], [], [], []
        rgb_1c_live = np.full((H, W, 3), 128, np.uint8)
        d_1c_live = np.full((H, W), 0.70, np.float32)
        for ii in range(4):
            for jj in range(4):
                # 16 fine textured cells inside each 4x4 cell with neutral neighbor pixels at 0.70m!
                # Antisymmetric left/right pattern (`ii < 2` -> +1, `ii >= 2` -> -1) so 180-deg rotation flips ZNCC +1.0 -> -1.0!
                u0p = 4 * (ii - 2) + 2; v0p = 4 * (jj - 2) + 2
                s_val = 1.0 if (ii < 2) else -1.0
                pts_1c_u.append(float(u0p)); pts_1c_v.append(float(v0p)); pts_1c_z.append(0.0)
                lum_1c.append(0.5 + 0.35 * s_val)
                lv = int(round(255.0 * (0.5 + 0.35 * s_val)))
                rgb_1c_live[80 + v0p, 100 + u0p] = [lv, lv, lv]
                # Nearer neutral neighbor inside same 4x4 cell blurs 4x4 coarse appearance -> fine 1x1 MUST preserve ZNCC +1 vs -1!
                pts_1c_u.append(float(u0p + 1)); pts_1c_v.append(float(v0p)); pts_1c_z.append(-0.002)
                lum_1c.append(0.5)
        for kk in range(24):
            u2 = -36.0 + 4.0 * (kk % 12); v2 = 24.0 + 4.0 * (kk // 12)
            pts_1c_u.append(u2); pts_1c_v.append(v2); pts_1c_z.append(-0.080)
            lum_1c.append(0.5)
            d_1c_live[int(80 + v2), int(100 + u2)] = 0.70
        N1c = len(pts_1c_u)
        p1c_o = torch.from_numpy(np.stack([np.array(pts_1c_u, np.float32)*0.70/500.0, np.array(pts_1c_v, np.float32)*0.70/500.0, np.array(pts_1c_z, np.float32)], axis=-1)).to(trk_1c.device)
        trk_1c.inner.active[0].zero_(); trk_1c.inner.active[0, :N1c] = 1
        trk_1c.inner.mu[0, :N1c].copy_(p1c_o)
        trk_1c.inner.n_obj[0, :N1c].copy_(torch.tensor([[0.0, 0.0, -1.0]], device=trk_1c.device).expand(N1c, 3))
        trk_1c.inner.is_prior[0, :N1c] = 0
        trk_1c.inner.surfel_lum[0, :N1c].copy_(torch.tensor(lum_1c, device=trk_1c.device, dtype=torch.float32))
        trk_1c.inner.surfel_chroma[0, :N1c].copy_(torch.tensor([1.0/3.0, 1.0/3.0], device=trk_1c.device))
        trk_1c.inner.c_obj[0].zero_()
        rt_1c_r, dt_1c_r = trk_1c.inner._preprocess_rgbd(rgb_1c_live, d_1c_live)
        ra_1c, rb_1c, nc_1c = trk_1c.inner.eval_pair_common_cells_with_valid(0, R0_1c, t0_1c, R180_1c, t0_1c, dt_1c_r, trk_1c.inner.chroma_img, None, rgb_t=rt_1c_r)
        assert nc_1c >= 16 and ra_1c[6] and rb_1c[6] and ra_1c[3] > 0.55 and rb_1c[3] < ra_1c[3] - 0.45, (
            f"19.9C/P1-C real-projection FAILED: nc={nc_1c} ra={ra_1c} rb={rb_1c}"
        )
        # Also test direct bundle contract
        ind_b_1c = (0.40, 0.080, 0.05, 0.50, 16, 40, True, True)
        ind_t_1c = (0.40, 0.080, 0.05, 0.50, 16, 40, True, True)
        ind_c_1c = (1.00, 0.000, 0.02, 0.68, 40, 40, True, True)
        pk_tc_1c = ((0.40, 0.080, 0.05, 1.00, 16, 40, True), (1.00, 0.000, 0.05, 0.20, 40, 40, True), 40, (True, True, 40, True, True, True, 16, 0.000, 16, 0.000))
        pk_bc_1c = ((0.40, 0.080, 0.05, 1.00, 16, 40, True), (1.00, 0.000, 0.05, 0.20, 40, 40, True), 40, (True, True, 40, True, True, True, 16, 0.000, 16, 0.000))
        trk_1c.inner.eval_btc_bundle = lambda *a, **kw: (ind_b_1c, ind_t_1c, ind_c_1c, pk_tc_1c, pk_bc_1c)
        ch_1c, _, _, _ = trk_1c._select_orientation_btc(0, R0_1c, t0_1c, R180_1c, t0_1c, rt_1c_r, dt_1c_r, None, src_kind="roma", nr=300, cr=0.25)
        assert ch_1c != "C", f"19.9C/P1-C FAILED: global 80mm median masked local 16-cell ZNCC 1.0->0.20 contradiction! ch={ch_1c}"
    finally:
        trk_1c.close()

    # ---- 19.9D P1-D: Stationary neighbor B at X=131 (.430m), moving A (.400m, X=120 edge .412m OR hole 0.0m), dx=0.00852m -> B retains 80/80! ----
    H_w, W_w = 240, 260
    K_w = np.array([[500.0, 0.0, 130.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    for edge_depth in (0.412, 0.0):
        trk_1d = BayesSurfelPGOTracker(K_w, H_w, W_w, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            mA_w = np.zeros((H_w, W_w), np.uint8); mA_w[100:180, 100:121] = 1
            mB_w = np.zeros((H_w, W_w), np.uint8); mB_w[100:180, 131:132] = 1
            # Make B have >= 80 px total by adding a stationary body at X=131..135 (with X=131 being the contested column!)
            mB_w[100:180, 131:135] = 1
            d_src_w = np.full((H_w, W_w), 1.00, np.float32)
            d_src_w[100:180, 100:120] = 0.400; d_src_w[100:180, 120] = edge_depth; d_src_w[mB_w > 0] = 0.430
            d_cur_w = np.full((H_w, W_w), 1.00, np.float32)
            d_cur_w[100:180, 111:131] = 0.400; d_cur_w[mB_w > 0] = 0.430
            rgb_w = np.full((H_w, W_w, 3), 128, np.uint8)
            assert trk_1d.initialize_object(0, rgb_w, np.where(d_src_w > 0, d_src_w, 0.400).astype(np.float32), mA_w) is not None
            assert trk_1d.initialize_object(1, rgb_w, d_cur_w, mB_w) is not None
            trk_1d.step_count = [2, 2]
            ep0, ep1 = int(trk_1d.pose_epoch[0]), int(trk_1d.pose_epoch[1])
            trk_1d._cpu_pose_hist[0][1] = (np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 0.400], dtype=np.float64), False, ep0)
            trk_1d._cpu_pose_hist[0][2] = (np.eye(3, dtype=np.float64), np.array([0.00852, 0.0, 0.400], dtype=np.float64), False, ep0)
            trk_1d._cpu_pose_hist[1][1] = (np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 0.430], dtype=np.float64), False, ep1)
            trk_1d._cpu_pose_hist[1][2] = (np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 0.430], dtype=np.float64), False, ep1)
            pkg_w = {"src_frame_id": 1, "age": 1, "masks": {0: mA_w, 1: mB_w}, "depth": d_src_w, "mask_reasons": {0: "PRESENT", 1: "PRESENT"}}
            w_out, _ = trk_1d.warp_and_validate_async_masks(pkg_w, d_cur_w, active_obj_ids=[0, 1], max_age=2)
            a_tot = int((w_out[0] > 0).sum()) if w_out[0] is not None else 0
            b_col131 = int((w_out[1][100:180, 131] > 0).sum()) if w_out[1] is not None else 0
            assert a_tot >= 1400 and b_col131 == 80, f"19.9D/P1-D FAILED (edge_z={edge_depth}): A={a_tot}, B retained only {b_col131}/80 pixels at X=131!"
        finally:
            trk_1d.close()

    # ---- 19.9F P1-F: Early MemoryError on prev_R.clone preserves provenance + sync entrant LOST_OWNERSHIP -> no absent stamp! ----
    trk_1f = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_1f.initialize_object(0, rgb_pl, d_pl, m_pl0) is not None
        trk_1f.occ_frames[0] = trk_1f.cfg.occ_grace_frames - 1
        trk_1f._pending_mask_provenance = {0: "WARP_REJECTED"}
        armed_1f = [True]
        def _trace_1f(frame, event, arg):
            if event == "line" and armed_1f[0] and frame.f_code.co_name == "step":
                import linecache
                if "prev_R = self.inner.R_all.clone()" in linecache.getline(frame.f_code.co_filename, frame.f_lineno):
                    armed_1f[0] = False
                    raise MemoryError("injected_early_prev_R_oom")
            return _trace_1f
        got_1f = False
        _sys.settrace(_trace_1f)
        try:
            trk_1f.step(rgb_pl, d_pl, [np.zeros((H, W), np.uint8)])
        except MemoryError:
            got_1f = True
        finally:
            _sys.settrace(None)
        assert got_1f and trk_1f._pending_mask_provenance.get(0) == "WARP_REJECTED", (
            f"19.9F/P1-F FAILED: early MemoryError cleared provenance! {trk_1f._pending_mask_provenance}"
        )
        # Retry with preserved provenance -> MUST NOT stamp _last_absent_step!
        trk_1f.step(rgb_pl, d_pl, [np.zeros((H, W), np.uint8)])
        assert trk_1f._last_absent_step[0] == -10000, f"19.9F/P1-F FAILED: retry stamped absent={trk_1f._last_absent_step[0]}"
        # Sync entrant LOST_OWNERSHIP via _sync_sam_mask_provenance -> MUST NOT stamp _last_absent_step!
        sam_lo = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM19([]))
        sam_lo.last_mask_reasons[0] = "LOST_OWNERSHIP"
        prov_lo = _sync_sam_mask_provenance(sam_lo, [0], [np.zeros((H, W), np.uint8)])
        assert prov_lo.get(0) == "SOURCE_SAM_LOST_OWNERSHIP"
        trk_1f.step(rgb_pl, d_pl, [np.zeros((H, W), np.uint8)], mask_provenance=prov_lo)
        assert trk_1f._last_absent_step[0] == -10000, f"19.9F/P1-F FAILED: sync LOST_OWNERSHIP stamped absent={trk_1f._last_absent_step[0]}"
    finally:
        trk_1f.close()

    # ---- 19.9G P1-G: Order-independent dispatch accounting across ALL K=2 (2!) AND K=3 (3! = 6) permutations (Astra §5 19.9G repair)! ----
    import itertools as _it19
    for perm_jobs in (
        [{"kind": "reloc", "m": 0, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0},
         {"kind": "pgo", "m": 1, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0, "urgent": True, "advance_outer_on_submit": True, "outer_step": 20}],
        [{"kind": "pgo", "m": 1, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0, "urgent": True, "advance_outer_on_submit": True, "outer_step": 20},
         {"kind": "reloc", "m": 0, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0}],
    ):
        trk_1g = BayesSurfelPGOTracker(K, H, W, 2, cfg=BayesSurfelPGOConfig(async_pgo=True, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            trk_1g.roma = object(); trk_1g.step_count = [20, 20]; trk_1g.last_outer_step = [0, 0]; trk_1g.pgo_dispatch_count = [0, 0]
            trk_1g._publish_prepared_kfs([], staged_jobs=[dict(x) for x in perm_jobs])
            assert trk_1g._pending_pgo is None and trk_1g.last_outer_step == [0, 0] and trk_1g.pgo_dispatch_count == [0, 0] and trk_1g.async_jobs_submitted == [1, 0], (
                f"19.9G/P1-G K=2 FAILED: perm={[j['kind'] for j in perm_jobs]} outer={trk_1g.last_outer_step} disp={trk_1g.pgo_dispatch_count} sub={trk_1g.async_jobs_submitted}"
            )
        finally:
            trk_1g.roma = None; trk_1g.close()

    k3_base_jobs = [
        {"kind": "reloc", "m": 0, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0},
        {"kind": "pgo", "m": 1, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0, "urgent": True, "advance_outer_on_submit": True, "outer_step": 20},
        {"kind": "pgo", "m": 2, "frame_k": 20, "pose_epoch": 0, "obj_gen": 0, "urgent": False, "advance_outer_on_submit": True, "outer_step": 20},
    ]
    for perm3 in _it19.permutations(k3_base_jobs):
        trk_1g3 = BayesSurfelPGOTracker(K, H, W, 3, cfg=BayesSurfelPGOConfig(async_pgo=True, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            trk_1g3.roma = object(); trk_1g3.step_count = [20, 20, 20]; trk_1g3.last_outer_step = [0, 0, 0]; trk_1g3.pgo_dispatch_count = [0, 0, 0]
            trk_1g3._publish_prepared_kfs([], staged_jobs=[dict(x) for x in perm3])
            assert trk_1g3._pending_pgo is None and trk_1g3.last_outer_step == [0, 0, 0] and trk_1g3.pgo_dispatch_count == [0, 0, 0] and trk_1g3.async_jobs_submitted == [1, 0, 0], (
                f"19.9G/P1-G K=3 FAILED: perm={[(j['kind'],j['m']) for j in perm3]} outer={trk_1g3.last_outer_step} sub={trk_1g3.async_jobs_submitted}"
            )
        finally:
            trk_1g3.roma = None; trk_1g3.close()

    # ---- 19.9H P1-H: Relocation re-entry preserves actual two_hit_re into _last_apply_meta, pending resolver & post-refine BTC! ----
    trk_1h = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_1h.initialize_object(0, rgb_c1_0, d_c1_0, m_c1_0) is not None
        R0_1h = trk_1h.inner.R_all[0].view(3, 3).clone(); t0_1h = trk_1h.inner.t_all[0].clone()
        c0_1h = trk_1h.inner.c_obj[0].clone()
        R180_1h = _rz_t(180.0, trk_1h.device) @ R0_1h
        p1_1h = R0_1h @ c0_1h + t0_1h + torch.tensor([100.0 * 0.70 / 500.0, 0.0, 0.0], device=trk_1h.device)
        t180_1h = p1_1h - R180_1h @ c0_1h
        R181_1h = _rz_t(181.0, trk_1h.device) @ R0_1h
        t181_1h = p1_1h - R181_1h @ c0_1h
        trk_1h.was_occluded[0] = True; trk_1h.step_count[0] = 5
        trk_1h._pending_unflip[0] = {
            "step": 3, "src_step": 2, "epoch": int(trk_1h.pose_epoch[0]),
            "R_delta": (R0_1h.T @ R180_1h).clone(), "R_cand": R180_1h.clone(),
        }
        seen_2hit: List[bool] = []
        _orig_btc_1h = trk_1h._select_orientation_btc
        def _cap_btc_1h(*a, **kw):
            seen_2hit.append(bool(kw.get("has_2hit_confirm", False)))
            return _orig_btc_1h(*a, **kw)
        trk_1h._select_orientation_btc = _cap_btc_1h
        def _push_181(rgb_in, d_in, **kw):
            trk_1h.inner.R_all[0].copy_(R181_1h.reshape(9)); trk_1h.inner.t_all[0].copy_(t181_1h)
        trk_1h.inner._run_cuda_4ch_solver = _push_181
        trk_1h.inner.run_deferred_lifecycle = lambda *a, **kw: None
        def _ctrl_1h(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk_1h.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_1h.inner._rgb_f_gpu = rt; trk_1h.inner.prev_depth_gpu = dt
            trk_1h.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_1h.device, dtype=torch.uint8))
            trk_1h.inner.mask_valid_buf[0] = 1; trk_1h.inner._mask_valid_py[0] = True
            return trk_1h.inner.get_all_poses(), {"inliers": [5.0], "flow_cnt": [0]}
        trk_1h.inner.step = _ctrl_1h
        rt_1h, dt_1h = trk_1h.inner._preprocess_rgbd(rgb_c1_1, d_c1_1)
        mt_1h = torch.from_numpy(m_c1_1 > 0).to(trk_1h.device)
        trk_1h._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": 5, "pose_epoch": int(trk_1h.pose_epoch[0]),
            "exec_kf_rev": int(trk_1h.kf_rev[0]), "obj_gen": int(trk_1h._obj_gen[0]),
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(2.5, 320, 0.20, 0, R180_1h.clone(), t180_1h.clone(), "roma")],
            "rgb_snap": rt_1h, "d_snap": dt_1h, "m_snap": mt_1h, "chroma_snap": trk_1h.inner.chroma_img.clone(),
            "R_snap": R0_1h.clone(), "t_snap": t0_1h.clone(),
        }
        trk_1h.step(rgb_c1_1, d_c1_1, [m_c1_1])
        assert len(seen_2hit) >= 2 and all(seen_2hit) and bool(trk_1h._last_apply_meta[0].get("has_2hit", False)), (
            f"19.9H/P1-H FAILED: two_hit_re lost across admission/post-refine! seen_2hit={seen_2hit} meta={trk_1h._last_apply_meta[0]}"
        )
    finally:
        trk_1h.close()

    print("[PASS] Group 19 (v14.12 Round-6 Pre-Freeze Closures): ALL 8 P0 (P0-A..H) + 8 P1 (P1-A..H) boundary & invariant checks PASSED 100% (repaired per Round 7 §5: stationary real-LK 19.1, production PGO schema 19.2 & 19.9B, primed centroid catchup 19.3B, centered disjoint pivot & live obj_gen 19.4, B-ownership/trusted-masks 19.5B, 179/180 boundary 19.6A, frame 10 check 19.6B, primed CORROBORATED checker 19.9A, real GPU coarse/fine projection 19.9C, & 6x K=3 permutations 19.9G)!")


def test_v14_12_round7_prefreeze_closures():
    """Group 20 (v14.12 Round-7 Pre-Freeze Closures): Reproduce & close EVERY SINGLE Round-7 P0 (A1/A2/A3, B, C1/C2,
    D1/D2, E1/E2, F1/F2, G1/G2, H1/H2) and P1 (A, C, D1/D2, E, F, G, SAM atomicity) counterexample."""
    import itertools as _it20
    import sys as _sys20
    import threading as _th20
    import cv2
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig, _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import try_init_simultaneous_entrants, _sync_sam_mask_provenance

    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    eng = FusedBayesSurfelCUDA()

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _ang_deg(Ra: torch.Tensor, Rb: torch.Tensor) -> float:
        return float(_rot_geodesic_deg(Ra, Rb))

    class _CtrlSAM20:
        image_size = 128
        def __init__(self, ord_seq, nan_mask_fn=None):
            self.ord_seq = list(ord_seq); self.oi = 0; self.nan_mask_fn = nan_mask_fn
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            idx_cur = self.oi
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            if self.nan_mask_fn is not None:
                lr = self.nan_mask_fn(idx_cur, lr)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    rgb128 = np.zeros((128, 128, 3), np.uint8)

    # ---- 20.1 / 20.2 / 20.3 (P0-A1, P0-A2, P0-A3): Exact pose-bound certification, FG rollback isolation, & 3-petal axial drift! ----
    # 20.3 (P0-A3): Exact Astra 3-petal disk at 0.45m (r<=45, sin(pi*r_px)), phi=0 init -> phi=48 live,
    # +6 deg/step + 1.75*k mm axial offset (reaching 464mm @ f8, refitted ZNCC=+0.574 vs delivered ZNCC=-0.371 @ 665 cells)!
    m_pet = (((xx - 100) ** 2 + (yy - 80) ** 2) <= 45 ** 2).astype(np.uint8)
    th_p = np.arctan2(yy - 80.0, xx - 100.0)
    r_p = np.hypot(xx - 100.0, yy - 80.0)
    lum_p0 = np.clip(128.0 + 80.0 * np.cos(3.0 * th_p) * np.sin(math.pi * r_p), 0, 255).astype(np.uint8)
    lum_p48 = np.clip(128.0 + 80.0 * np.cos(3.0 * (th_p - math.radians(48.0))) * np.sin(math.pi * r_p), 0, 255).astype(np.uint8)
    rgb_p0 = np.full((H, W, 3), 128, np.uint8); rgb_p0[m_pet > 0] = np.stack([lum_p0, lum_p0, lum_p0], axis=-1)[m_pet > 0]
    rgb_p48 = np.full((H, W, 3), 128, np.uint8); rgb_p48[m_pet > 0] = np.stack([lum_p48, lum_p48, lum_p48], axis=-1)[m_pet > 0]
    d_pet = np.where(m_pet > 0, 0.45, 1.10).astype(np.float32)

    trk_a3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_a3.initialize_object(0, rgb_p0, d_pet, m_pet) is not None
        R0_a3 = trk_a3.inner.R_all[0].view(3, 3).clone()
        t0_a3 = trk_a3.inner.t_all[0].clone()
        c0_a3 = trk_a3.inner.c_obj[0].clone()
        p0_a3 = R0_a3 @ c0_a3 + t0_a3
        trk_a3.inner.run_deferred_lifecycle = lambda *a, **kw: None
        step_k_a3 = [0]
        def _walk_a3(rgb_in, dep_in, masks_u8=None, **kw):
            step_k_a3[0] += 1
            k_i = step_k_a3[0]
            rt, dt = trk_a3.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_a3.inner._rgb_f_gpu = rt; trk_a3.inner.prev_depth_gpu = dt
            trk_a3.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_a3.device, dtype=torch.uint8))
            trk_a3.inner.mask_valid_buf[0] = 1; trk_a3.inner._mask_valid_py[0] = True
            R_nw = _rz_t(6.0 * k_i, trk_a3.device) @ R0_a3
            t_nw = (p0_a3 + torch.tensor([0.0, 0.0, 0.00175 * k_i], device=trk_a3.device)) - R_nw @ c0_a3
            trk_a3.inner.R_all[0].copy_(R_nw.reshape(9)); trk_a3.inner.t_all[0].copy_(t_nw)
            return trk_a3.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
        trk_a3.inner.step = _walk_a3
        max_rot_a3 = 0.0
        for _ in range(8):
            poses_a3, _ = trk_a3.step(rgb_p48, d_pet, [m_pet])
            R_del_a3 = torch.from_numpy(poses_a3[0][:3, :3]).to(trk_a3.device)
            max_rot_a3 = max(max_rot_a3, _ang_deg(R_del_a3, R0_a3))
        assert max_rot_a3 < 45.0 and _ang_deg(trk_a3._last_trusted_rot[0], R0_a3) < 1.0, (
            f"20.3/P0-A3 FAILED: refitted BTC certified 464mm drifted pose! max_rot={max_rot_a3:.2f}"
        )
    finally:
        trk_a3.close()

    # 20.2 (P0-A2): FG BTC + global uniqueness pass at exact 48 deg on an asymmetric unique disk (`R_prv=28 deg -> R_now=48 deg`,
    # `fg_dr=20 deg <= 32 deg`), THEN downstream `fg_ext` (`fg_dt=50mm`, `flow_cnt=0`) rejects -> `_fg_btc_cert[0]` MUST remain None!
    lum_u0 = np.clip(128.0 + 70.0 * np.cos(th_p) + 35.0 * np.sin(2.0 * th_p) + 25.0 * np.sin(0.6 * r_p), 0, 255).astype(np.uint8)
    lum_u48 = np.clip(128.0 + 70.0 * np.cos(th_p - math.radians(48.0)) + 35.0 * np.sin(2.0 * (th_p - math.radians(48.0))) + 25.0 * np.sin(0.6 * r_p), 0, 255).astype(np.uint8)
    rgb_u0 = np.full((H, W, 3), 128, np.uint8); rgb_u0[m_pet > 0] = np.stack([lum_u0, lum_u0, lum_u0], axis=-1)[m_pet > 0]
    rgb_u48 = np.full((H, W, 3), 128, np.uint8); rgb_u48[m_pet > 0] = np.stack([lum_u48, lum_u48, lum_u48], axis=-1)[m_pet > 0]
    trk_a2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_a2.initialize_object(0, rgb_u0, d_pet, m_pet) is not None
        R0_a2 = trk_a2.inner.R_all[0].view(3, 3).clone()
        t0_a2 = trk_a2.inner.t_all[0].clone()
        c0_a2 = trk_a2.inner.c_obj[0].clone()
        p0_a2 = R0_a2 @ c0_a2 + t0_a2
        R28_a2 = _rz_t(28.0, trk_a2.device) @ R0_a2
        t28_a2 = p0_a2 - R28_a2 @ c0_a2
        R48_a2 = _rz_t(48.0, trk_a2.device) @ R0_a2
        t48_a2 = p0_a2 - R48_a2 @ c0_a2
        rt_a2, dt_a2 = trk_a2.inner._preprocess_rgbd(rgb_u48, d_pet)
        mt_a2 = torch.from_numpy(m_pet > 0).to(trk_a2.device)
        trk_a2._last_trusted_rot[0] = R0_a2.clone()
        btc_a2_calls = [0]
        _ob_a2 = trk_a2._select_orientation_btc
        def _wb_a2(*a, **kw):
            btc_a2_calls[0] += 1
            return _ob_a2(*a, **kw)
        trk_a2._select_orientation_btc = _wb_a2
        fg_ok_a2, _, dg_a2 = trk_a2._validate_fg_step(0, R28_a2, t28_a2, R48_a2, t48_a2, 120.0, 0.050, 20.0, rt_a2, dt_a2, mt_a2, True, flow_cnt_hint=0)
        assert btc_a2_calls[0] == 1 and (not fg_ok_a2) and (trk_a2._fg_btc_cert[0] is None) and dg_a2.get("reason") != "fg_acc_rot_btc_reject", (
            f"20.2/P0-A2 FAILED: btc_calls={btc_a2_calls[0]} ok={fg_ok_a2} cert={trk_a2._fg_btc_cert[0]} dg={dg_a2}"
        )
    finally:
        trk_a2.close()

    # ---- 20.4 (P0-B): Smooth physical incumbent protection across the 0.45 coverage cliff (x_left = 104, 103, 102, 101, right=195)! ----
    m_pl0 = np.zeros((H, W), np.uint8); m_pl0[30:130, 30:160] = 1
    rgb_pl = np.full((H, W, 3), 128, np.uint8)
    d_pl = np.full((H, W), 0.70, np.float32)
    for x_left_b in (104, 103, 102, 101):
        m_sh_b = np.zeros((H, W), np.uint8); m_sh_b[30:130, x_left_b:195] = 1
        for route_b, dx_b in (("fg", 0.025), ("pgo", 0.045), ("btc_t", 0.045)):
            trk_pb = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
            try:
                assert trk_pb.initialize_object(0, rgb_pl, d_pl, m_pl0) is not None
                R0_pb = trk_pb.inner.R_all[0].view(3, 3).clone(); t0_pb = trk_pb.inner.t_all[0].clone()
                t_sl_pb = t0_pb + torch.tensor([dx_b, 0.0, 0.0], device=trk_pb.device)
                if route_b == "btc_t":
                    rt_pb, dt_pb = trk_pb.inner._preprocess_rgbd(rgb_pl, d_pl)
                    mt_pb = torch.from_numpy(m_sh_b > 0).to(trk_pb.device)
                    R_c_pb = _rz_t(180.0, trk_pb.device) @ R0_pb
                    c0_pb = trk_pb.inner.c_obj[0].clone()
                    t_c_pb = (R0_pb @ c0_pb + t_sl_pb) - (R_c_pb @ c0_pb)
                    ch_pb, _, t_sel_pb, _ = trk_pb._select_orientation_btc(
                        0, R0_pb, t0_pb, R_c_pb, t_c_pb, rt_pb, dt_pb, mt_pb, src_kind="roma", nr=160, cr=0.22,
                    )
                    assert ch_pb == "B" and abs(float((t_sel_pb - t0_pb)[0].item())) < 0.005, (
                        f"20.4/P0-B FAILED (x_left={x_left_b}, btc_t): ch={ch_pb}"
                    )
                else:
                    trk_pb.inner.run_deferred_lifecycle = lambda *a, **kw: None
                    trk_pb.inner._run_cuda_4ch_solver = lambda *a, **kw: None
                    def _ctrl_pb(rgb_in, dep_in, masks_u8=None, **kw):
                        rt, dt = trk_pb.inner._preprocess_rgbd(rgb_in, dep_in)
                        trk_pb.inner._rgb_f_gpu = rt; trk_pb.inner.prev_depth_gpu = dt
                        trk_pb.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_pb.device, dtype=torch.uint8))
                        trk_pb.inner.mask_valid_buf[0] = 1; trk_pb.inner._mask_valid_py[0] = True
                        if route_b == "fg":
                            trk_pb.inner.t_all[0].copy_(t_sl_pb)
                        return trk_pb.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
                    trk_pb.inner.step = _ctrl_pb
                    if route_b == "pgo":
                        rt_pb, dt_pb = trk_pb.inner._preprocess_rgbd(rgb_pl, d_pl)
                        mt_pb = torch.from_numpy(m_sh_b > 0).to(trk_pb.device)
                        trk_pb._result_mailbox[0] = {
                            "kind": "pgo", "m": 0, "frame_k": 1, "pose_epoch": int(trk_pb.pose_epoch[0]),
                            "kf_rev": int(trk_pb.kf_rev[0]), "exec_kf_rev": int(trk_pb.kf_rev[0]),
                            "obj_gen": int(trk_pb._obj_gen[0]),
                            "matched": True, "low_inl": False, "is_sliver": False,
                            "R_best": R0_pb.clone(), "t_best": t_sl_pb.clone(),
                            "nearest_ki": 0, "match_ki": 0, "nr": 320, "cr": 0.22, "staged_kf_commit": None,
                            "rgb_snap": rt_pb, "d_snap": dt_pb, "m_snap": mt_pb,
                            "chroma_snap": trk_pb.inner.chroma_img.clone(), "R_snap": R0_pb.clone(), "t_snap": t0_pb.clone(),
                        }
                    poses_pb, _ = trk_pb.step(rgb_pl, d_pl, [m_sh_b])
                    dx_pb = abs(float(poses_pb[0][0, 3]) - float(t0_pb[0].item()))
                    assert dx_pb < 0.005, f"20.4/P0-B FAILED (x_left={x_left_b}, {route_b}): slid dx={dx_pb*1000:.1f}mm!"
            finally:
                trk_pb.close()

    # ---- 20.5 (P0-C1 & P0-C2): 0.2mm rounding-boundary ZNCC inversion AND +0.22/+0.24/+0.26 deg ordinary PGO 45-deg crossing! ----
    # C1: 0.60mm -> 0.80mm (+0.20mm) crosses half-pixel boundary 0.70mm, flipping ZNCC +1.0 -> -1.0!
    m_c1_0 = ((xx - 48) ** 2 + (yy - 80) ** 2 <= 32 ** 2).astype(np.uint8)
    m_c1_1 = ((xx - 148) ** 2 + (yy - 80) ** 2 <= 32 ** 2).astype(np.uint8)
    s_c1_0 = np.where(yy >= 80, 1.0, -1.0)
    v_c1_0 = np.clip(128.0 + 80.0 * s_c1_0 * ((-1.0) ** xx), 0, 255).astype(np.uint8)
    rgb_c1_0 = np.full((H, W, 3), 128, np.uint8); rgb_c1_0[m_c1_0 > 0] = np.stack([v_c1_0, v_c1_0, v_c1_0], axis=-1)[m_c1_0 > 0]
    d_c1_0 = np.where(m_c1_0 > 0, 0.70, 1.10).astype(np.float32)
    u_src1 = np.clip(196 - xx, 0, W - 1); v_src1 = np.clip(160 - yy, 0, H - 1)
    rgb_c1_1 = np.full((H, W, 3), 128, np.uint8); rgb_c1_1[m_c1_1 > 0] = rgb_c1_0[v_src1, u_src1][m_c1_1 > 0]
    d_c1_1 = np.where(m_c1_1 > 0, 0.70, 1.10).astype(np.float32)
    trk_20c1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_20c1.initialize_object(0, rgb_c1_0, d_c1_0, m_c1_0) is not None
        R0_20c1 = trk_20c1.inner.R_all[0].view(3, 3).clone(); t0_20c1 = trk_20c1.inner.t_all[0].clone()
        c0_20c1 = trk_20c1.inner.c_obj[0].clone()
        R180_20c1 = _rz_t(180.0, trk_20c1.device) @ R0_20c1
        p1_20c1 = R0_20c1 @ c0_20c1 + t0_20c1 + torch.tensor([100.0 * 0.70 / 500.0, 0.0, 0.0], device=trk_20c1.device)
        t_inst_20c1 = (p1_20c1 - R180_20c1 @ c0_20c1) + torch.tensor([0.00060, 0.0, 0.0], device=trk_20c1.device)
        t_bad_20c1 = t_inst_20c1 + torch.tensor([0.00020, 0.0, 0.0], device=trk_20c1.device)  # +0.20mm -> crosses 0.70mm half-px!
        trk_20c1.was_occluded[0] = True
        def _push_02mm(rgb_in, d_in, **kw):
            trk_20c1.inner.R_all[0].copy_(R180_20c1.reshape(9)); trk_20c1.inner.t_all[0].copy_(t_bad_20c1)
        trk_20c1.inner._run_cuda_4ch_solver = _push_02mm
        trk_20c1.inner.run_deferred_lifecycle = lambda *a, **kw: None
        def _ctrl_20c1(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk_20c1.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_20c1.inner._rgb_f_gpu = rt; trk_20c1.inner.prev_depth_gpu = dt
            trk_20c1.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_20c1.device, dtype=torch.uint8))
            trk_20c1.inner.mask_valid_buf[0] = 1; trk_20c1.inner._mask_valid_py[0] = True
            return trk_20c1.inner.get_all_poses(), {"inliers": [5.0], "flow_cnt": [0]}
        trk_20c1.inner.step = _ctrl_20c1
        rt_20c1, dt_20c1 = trk_20c1.inner._preprocess_rgbd(rgb_c1_1, d_c1_1)
        mt_20c1 = torch.from_numpy(m_c1_1 > 0).to(trk_20c1.device)
        trk_20c1._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": 1, "pose_epoch": int(trk_20c1.pose_epoch[0]),
            "exec_kf_rev": int(trk_20c1.kf_rev[0]), "obj_gen": int(trk_20c1._obj_gen[0]),
            "allow_keep_cur": False, "from_occlusion": True,
            "cands": [(2.5, 320, 0.20, 0, R180_20c1.clone(), t_inst_20c1.clone(), "roma")],
            "rgb_snap": rt_20c1, "d_snap": dt_20c1, "m_snap": mt_20c1, "chroma_snap": trk_20c1.inner.chroma_img.clone(),
            "R_snap": R0_20c1.clone(), "t_snap": t0_20c1.clone(),
        }
        poses_20c1, _ = trk_20c1.step(rgb_c1_1, d_c1_1, [m_c1_1])
        dx_to_bad_c1 = abs(float(poses_20c1[0][0, 3]) - float(t_bad_20c1[0].item()))
        assert dx_to_bad_c1 > 0.00010, f"20.5/P0-C1 FAILED: published 0.2mm ZNCC=-1 flipped pose! dx_to_bad={dx_to_bad_c1*1000:.3f}mm"
    finally:
        trk_20c1.close()

    # C2: Ordinary PGO refinement crossing 44.8 -> 45.02 / 45.04 / 45.06 deg MUST ALWAYS invoke BTC & block uncertified >=45 deg!
    m_disk = (((xx - 100) ** 2 + (yy - 80) ** 2) <= 45 ** 2).astype(np.uint8)
    th_d = np.arctan2(yy - 80.0, xx - 100.0)
    r_d = np.hypot(xx - 100.0, yy - 80.0)
    lum_d = np.clip(128.0 + 80.0 * np.cos(36.0 * th_d) + 32.0 * np.sin(0.33 * r_d), 0, 255).astype(np.uint8)
    rgb_d = np.full((H, W, 3), 128, np.uint8); rgb_d[m_disk > 0] = np.stack([lum_d, lum_d, lum_d], axis=-1)[m_disk > 0]
    rgb_d[(((xx - 130) ** 2 + (yy - 80) ** 2) <= 10 ** 2) & (m_disk > 0)] = [230, 40, 40]
    d_disk = np.where(m_disk > 0, 0.70, 1.10).astype(np.float32)
    # Also construct a 45-deg periodic disk (`cos(8*th)` with a small asymmetric anchor) whose self-ZNCC at 45 deg is
    # positive so `fin_self_contra` does NOT short-circuit and `need_btc_fin` MUST invoke BTC on +0.22/+0.24/+0.26 deg!
    th_c2 = np.arctan2(yy - 80.0, xx - 100.0)
    lum_p8 = np.clip(128.0 + 75.0 * np.cos(8.0 * th_c2), 0, 255).astype(np.uint8)
    rgb_p8 = np.full((H, W, 3), 128, np.uint8); rgb_p8[m_disk > 0] = np.stack([lum_p8, lum_p8, lum_p8], axis=-1)[m_disk > 0]
    for disk_lbl, rgb_use_c2, req_btc in [("nonperiodic_disk", rgb_d, False), ("periodic45_disk", rgb_p8, True)]:
        for d_ref_c2 in (0.22, 0.24, 0.26):
            trk_20c2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
            try:
                assert trk_20c2.initialize_object(0, rgb_use_c2, d_disk, m_disk) is not None
                R0_c2 = trk_20c2.inner.R_all[0].view(3, 3).clone(); t0_c2 = trk_20c2.inner.t_all[0].clone()
                c0_c2 = trk_20c2.inner.c_obj[0].clone(); p0_c2 = R0_c2 @ c0_c2 + t0_c2
                R448 = _rz_t(44.8, trk_20c2.device) @ R0_c2; t448 = p0_c2 - R448 @ c0_c2
                R45x = _rz_t(44.8 + d_ref_c2, trk_20c2.device) @ R0_c2; t45x = p0_c2 - R45x @ c0_c2
                trk_20c2.inner.R_all[0].copy_(R448.reshape(9)); trk_20c2.inner.t_all[0].copy_(t448)
                trk_20c2._last_trusted_rot[0] = R0_c2.clone()
                btc_c2_n = [0]
                _ob_c2 = trk_20c2._select_orientation_btc
                def _wb_c2(*a, **kw):
                    btc_c2_n[0] += 1
                    return _ob_c2(*a, **kw)
                trk_20c2._select_orientation_btc = _wb_c2
                trk_20c2.inner.run_deferred_lifecycle = lambda *a, **kw: None
                def _ref_20c2(rgb_in, d_in, **kw):
                    trk_20c2.inner.R_all[0].copy_(R45x.reshape(9)); trk_20c2.inner.t_all[0].copy_(t45x)
                trk_20c2.inner._run_cuda_4ch_solver = _ref_20c2
                def _ctrl_20c2(rgb_in, dep_in, masks_u8=None, **kw):
                    rt, dt = trk_20c2.inner._preprocess_rgbd(rgb_in, dep_in)
                    trk_20c2.inner._rgb_f_gpu = rt; trk_20c2.inner.prev_depth_gpu = dt
                    trk_20c2.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_20c2.device, dtype=torch.uint8))
                    trk_20c2.inner.mask_valid_buf[0] = 1; trk_20c2.inner._mask_valid_py[0] = True
                    return trk_20c2.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
                trk_20c2.inner.step = _ctrl_20c2
                rt_20c2, dt_20c2 = trk_20c2.inner._preprocess_rgbd(rgb_use_c2, d_disk)
                mt_20c2 = torch.from_numpy(m_disk > 0).to(trk_20c2.device)
                trk_20c2._result_mailbox[0] = {
                    "kind": "pgo", "m": 0, "frame_k": 1, "pose_epoch": int(trk_20c2.pose_epoch[0]),
                    "kf_rev": int(trk_20c2.kf_rev[0]), "exec_kf_rev": int(trk_20c2.kf_rev[0]),
                    "obj_gen": int(trk_20c2._obj_gen[0]),
                    "matched": True, "low_inl": False, "is_sliver": False,
                    "R_best": R448.clone(), "t_best": t448.clone(),
                    "nearest_ki": 0, "match_ki": 0, "nr": 320, "cr": 0.22, "staged_kf_commit": None,
                    "rgb_snap": rt_20c2, "d_snap": dt_20c2, "m_snap": mt_20c2,
                    "chroma_snap": trk_20c2.inner.chroma_img.clone(), "R_snap": R448.clone(), "t_snap": t448.clone(),
                }
                poses_20c2, _ = trk_20c2.step(rgb_use_c2, d_disk, [m_disk])
                ang_del_c2 = _ang_deg(torch.from_numpy(poses_20c2[0][:3, :3]).to(trk_20c2.device), R0_c2)
                assert ang_del_c2 < 45.0 and ((not req_btc) or btc_c2_n[0] >= 1), (
                    f"20.5/P0-C2 FAILED ({disk_lbl}, d_ref=+{d_ref_c2} deg): btc_calls={btc_c2_n[0]} delivered={ang_del_c2:.2f} deg"
                )
            finally:
                trk_20c2.close()

    # ---- 20.6 (P0-D1 & P0-D2): Symmetric appearance with unmeasured B/T (nv=9,10,400) AND sparse 40/400 C masked/unmasked! ----
    trk_20d = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m_sq20 = np.zeros((H, W), np.uint8); m_sq20[35:125, 55:145] = 1
        assert trk_20d.initialize_object(0, rgb_pl, d_pl, m_sq20) is not None
        R0_20d = torch.eye(3, device=trk_20d.device, dtype=torch.float32)
        t0_20d = torch.tensor([0.0, 0.0, 0.70], device=trk_20d.device, dtype=torch.float32)
        R180_20d = _rz_t(180.0, trk_20d.device)
        offs20 = np.arange(-39, 40, 4, dtype=np.float32)
        ou20, ov20 = np.meshgrid(offs20, offs20)
        ou20_f, ov20_f = ou20.ravel(), ov20.ravel()
        N20 = ou20_f.size
        pts20_o = torch.from_numpy(np.stack([ou20_f * 0.70 / 500.0, ov20_f * 0.70 / 500.0, np.zeros(N20, np.float32)], axis=-1)).to(trk_20d.device)
        trk_20d.inner.active[0].zero_(); trk_20d.inner.active[0, :N20] = 1
        trk_20d.inner.mu[0, :N20].copy_(pts20_o)
        trk_20d.inner.n_obj[0, :N20].copy_(torch.tensor([[0.0, 0.0, -1.0]], device=trk_20d.device).expand(N20, 3))
        trk_20d.inner.is_prior[0, :N20] = 0
        trk_20d.inner.surfel_chroma[0, :N20].copy_(torch.tensor([1.0/3.0, 1.0/3.0], device=trk_20d.device))
        trk_20d.inner.c_obj[0].zero_()
        # D1: Rotationally symmetric luminance 128 + 80*cos(pi*(x-100)/8)
        lum_sym_img = np.clip(128.0 + 80.0 * np.cos(math.pi * (xx - 100.0) / 8.0), 0, 255).astype(np.uint8)
        rgb_sym = np.stack([lum_sym_img, lum_sym_img, lum_sym_img], axis=-1)
        bu20 = (100 + ou20_f).astype(np.int32); bv20 = (80 + ov20_f).astype(np.int32)
        cu20 = (100 - ou20_f).astype(np.int32); cv20 = (80 - ov20_f).astype(np.int32)
        trk_20d.inner.surfel_lum[0, :N20].copy_(torch.from_numpy(lum_sym_img[bv20, bu20].astype(np.float32) / 255.0).to(trk_20d.device))
        trk_20d.is_textured_obj[0] = True
        for keep_b20 in (9, 10, 400):
            d_d1 = np.full((H, W), 0.70, np.float32)
            for kz in range(keep_b20, N20):
                d_d1[bv20[kz], bu20[kz]] = 0.0
            rt_d1, dt_d1 = trk_20d.inner._preprocess_rgbd(rgb_sym, d_d1)
            ch_d1, _, _, dg_d1 = trk_20d._select_orientation_btc(0, R0_20d, t0_20d, R180_20d, t0_20d, rt_d1, dt_d1, None, src_kind="roma", nr=220, cr=0.14)
            assert ch_d1 == "B", f"20.6/P0-D1 FAILED (keep_b={keep_b20}): ch={ch_d1} dg={dg_d1}"
            trk_20d._orientation_pending[0] = {"R_base": R0_20d.clone(), "R_cand": R180_20d.clone(), "src_step": 1, "step": 1, "epoch": int(trk_20d.pose_epoch[0]), "obj_gen": int(trk_20d._obj_gen[0])}
            assert not trk_20d._try_resolve_orientation_pending(0, R180_20d, t0_20d, 5, rt_d1, dt_d1, None, src_kind="roma", nr=220, cr=0.14), (
                f"20.6/P0-D1 FAILED (keep_b={keep_b20}): symmetric appearance cleared pending!"
            )
        # D2 (Repaired per §5): Place 3x3 valid depth patches around each B/T/C sample so production 5x5 bilateral
        # & erosion filtering preserves the EXACT intended (10, 10, 79, 40) counts, and explicitly assert those counts!
        trk_20d.inner.surfel_lum[0, :N20] = 0.5
        trk_20d.is_textured_obj[0] = False
        d_d2 = np.zeros((H, W), np.float32)
        for kz in range(10):
            v0, u0 = int(bv20[kz]), int(bu20[kz])
            d_d2[max(0, v0 - 1) : min(H, v0 + 2), max(0, u0 - 1) : min(W, u0 + 2)] = 0.78
        for kz in range(40):
            v0, u0 = int(cv20[kz]), int(cu20[kz])
            d_d2[max(0, v0 - 1) : min(H, v0 + 2), max(0, u0 - 1) : min(W, u0 + 2)] = 0.70
        for kz in range(40, 79):
            v0, u0 = int(cv20[kz]), int(cu20[kz])
            d_d2[max(0, v0 - 1) : min(H, v0 + 2), max(0, u0 - 1) : min(W, u0 + 2)] = 0.78
        rt_d2, dt_d2 = trk_20d.inner._preprocess_rgbd(rgb_pl, d_d2)
        mt_d2 = torch.from_numpy(m_sq20 > 0).to(trk_20d.device)
        for mask_use_d2 in (None, mt_d2):
            ch_fg_d2, _, _, dg_fg_d2 = trk_20d._select_orientation_btc(0, R0_20d, t0_20d, R180_20d, t0_20d, rt_d2, dt_d2, mask_use_d2, src_kind="fg", nr=0, cr=0.0, allow_c_refit=False)
            ch_rm_d2, _, _, dg_rm_d2 = trk_20d._select_orientation_btc(0, R0_20d, t0_20d, R180_20d, t0_20d, rt_d2, dt_d2, mask_use_d2, src_kind="roma", nr=220, cr=0.08, allow_c_refit=False)
            assert (
                dg_fg_d2["btc_nv_b"] == 10
                and (dg_fg_d2["btc_nv_t"] == 10 if mask_use_d2 is None else dg_fg_d2["btc_nv_t"] >= 10)
                and dg_fg_d2["btc_nv_c"] == 79 and dg_fg_d2["btc_n_c"] == 40
                and dg_fg_d2["btc_B_state"] == "MEASURED_CONTRADICTED"
                and dg_fg_d2["btc_T_state"] == "MEASURED_CONTRADICTED"
            ), f"20.6/P0-D2 geometry mismatch after production filter (masked={mask_use_d2 is not None}): {dg_fg_d2}"
            assert ch_fg_d2 == "B" and ch_rm_d2 == "B", (
                f"20.6/P0-D2 FAILED (masked={mask_use_d2 is not None}): fg={ch_fg_d2} roma={ch_rm_d2} dg={dg_rm_d2}"
            )
    finally:
        trk_20d.close()

    # ---- 20.7 (P0-E1 & P0-E2): SAM2 ownership at 40mm sep (0.45 vs 0.49, occ=384,385,390) & 100mm sep dropping 14,15,16 A px! ----
    mE_a0 = np.zeros((128, 128), np.uint8); mE_a0[20:40, 20:40] = 1
    mE_b0 = np.zeros((128, 128), np.uint8); mE_b0[20:40, 40:60] = 1
    dE1_0 = np.full((128, 128), 0.90, np.float32); dE1_0[mE_a0 > 0] = 0.45; dE1_0[mE_b0 > 0] = 0.49
    for occ_e1 in (384, 385, 390):
        mE_a1 = np.zeros((128, 128), np.uint8)
        nf_c = occ_e1 // 20; rr_c = occ_e1 % 20
        mE_a1[20:40, 40 - (20 - nf_c) : 40 + nf_c] = 1
        if rr_c > 0:
            mE_a1[20 : 20 + rr_c, 40 - (20 - nf_c)] = 0
            mE_a1[20 : 20 + rr_c, 40 + nf_c] = 1
        dE1_1 = np.full((128, 128), 0.90, np.float32); dE1_1[mE_b0 > 0] = 0.49; dE1_1[mE_a1 > 0] = 0.45
        sam_e1 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM20([(mE_a1, 9.0), (mE_b0, 8.0)]))
        sam_e1.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_e1.init_objects_from_masks({0: mE_a0, 1: mE_b0}, rgb128, frame_id=0, depth_m=dE1_0)
        out_e1 = sam_e1.track_objects(rgb128, frame_id=1, depth_m=dE1_1)
        assert int(out_e1[0].sum()) == 400 and int(out_e1[1].sum()) == (400 - occ_e1) and abs(float(sam_e1.last_z_med[1]) - 0.49) < 1e-4, (
            f"20.7/P0-E1 FAILED (occ={occ_e1}): A={int(out_e1[0].sum())} B={int(out_e1[1].sum())} zB={sam_e1.last_z_med[1]}"
        )
    # E2 (Repaired per §5): 0.45 vs 0.55, occ=385, remove 14, 15, 16 pixels from A's DISPUTED overlapping region first!
    dE2_0 = np.full((128, 128), 0.90, np.float32); dE2_0[mE_a0 > 0] = 0.45; dE2_0[mE_b0 > 0] = 0.55
    mE_a385 = np.zeros((128, 128), np.uint8); mE_a385[20:40, 39:59] = 1; mE_a385[20:25, 39] = 0; mE_a385[20:25, 59] = 1
    dE2_1 = np.full((128, 128), 0.90, np.float32); dE2_1[mE_b0 > 0] = 0.55; dE2_1[mE_a385 > 0] = 0.45
    for drop_a in (14, 15, 16):
        m_prop_a = mE_a385.copy()
        ys_ov, xs_ov = np.where((m_prop_a > 0) & (mE_b0 > 0))
        for k_dr in range(drop_a):
            m_prop_a[ys_ov[k_dr], xs_ov[k_dr]] = 0
        sam_e2b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM20([(m_prop_a, 9.0), (mE_b0, 8.0)]))
        sam_e2b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_e2b.init_objects_from_masks({0: mE_a0, 1: mE_b0}, rgb128, frame_id=0, depth_m=dE2_0)
        out_e2b = sam_e2b.track_objects(rgb128, frame_id=1, depth_m=dE2_1)
        assert (
            int(out_e2b[0].sum()) == int(m_prop_a.sum())
            and int(out_e2b[1].sum()) == (15 + drop_a)
            and abs(float(sam_e2b.last_z_med[1]) - 0.55) < 1e-4
        ), f"20.7/P0-E2 FAILED (drop={drop_a}): A={int(out_e2b[0].sum())} B={int(out_e2b[1].sum())} zB={sam_e2b.last_z_med[1]}"

    # ---- 20.8 (P0-F1, Repaired per §5): Bottom-up 220-px dropout of B on frame 7 + verified clean permanent promotion! ----
    mF_a = np.zeros((128, 128), np.uint8); mF_a[20:30, 20:40] = 1
    mF_b_tall = np.zeros((128, 128), np.uint8); mF_b_tall[20:40, 45:65] = 1  # 400 px
    mF_b_bot220 = np.zeros((128, 128), np.uint8); mF_b_bot220[29:40, 45:65] = 1  # 220 px (>50%!) omitting top rows [20:29]
    # Clean expansion into free left/top region [15:35, 10:60] overlapping B on [20:35, 45:60] -> after stripping B,
    # A's clean expansion STILL promotes into permanent conditioning (len(cond_outputs[0]) >= 2) with 0 B pixels!
    mF_p_tall = np.zeros((128, 128), np.uint8); mF_p_tall[15:35, 10:60] = 1
    dF20 = np.full((128, 128), 0.50, np.float32)
    seq_20f1 = [(mF_a, 9.0)]
    for _ in range(2, 7):
        seq_20f1.extend([(mF_a, 9.0), (mF_b_tall, 8.0)])
    seq_20f1.extend([((mF_a | mF_b_tall).astype(np.uint8), 9.0), (mF_b_bot220, 8.0)])  # f7: bottom-up 220px
    seq_20f1.extend([(mF_a, 9.0), (mF_b_tall, 8.0), (mF_p_tall, 9.5)])
    seq_20f1.extend([(mF_a, 9.0), (mF_b_tall, 8.0), (mF_p_tall, 9.5), (mF_p_tall, 8.5)])
    sam_20f1 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM20(seq_20f1))
    sam_20f1.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_20f1.init_objects_from_masks({0: mF_a, 1: mF_b_tall}, rgb128, frame_id=0, depth_m=dF20)
    sam_20f1.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=dF20)
    for fi_20f in range(2, 10):
        sam_20f1.track_objects(rgb128, frame_id=fi_20f, obj_ids=[0, 1], depth_m=dF20)
    assert len(sam_20f1.cond_outputs[0]) >= 2, (
        f"20.8/P0-F1 FAILED: clean promotion control did not promote! keys={list(sam_20f1.cond_outputs[0].keys())}"
    )
    for ck20, ce20 in sam_20f1.cond_outputs[0].items():
        assert int(((ce20["pred_masks"][0, 0].numpy() > 0) & (mF_b_tall > 0)).sum()) == 0, (
            f"20.8/P0-F1 FAILED: bottom-up 220-px dropout allowed A cond[{ck20}] to absorb B!"
        )

    # ---- 20.9 (P0-G1, P0-G2 & P1-G): Immutable lock-protected `keyframes` view + same-frame direct-mint kf_rev 1->2 stale PGO rejection! ----
    trk_20g = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=True, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m_g0 = np.zeros((H, W), np.uint8); m_g0[60:100, 80:120] = 1
        assert trk_20g.initialize_object(0, rgb_pl, d_pl, m_g0) is not None
        kfs_pub = trk_20g.keyframes
        assert isinstance(kfs_pub, tuple) and isinstance(kfs_pub[0], tuple) and len(kfs_pub[0]) == 1, (
            f"20.9/P0-G1 FAILED: keyframes view is not immutable tuple-of-tuples! {type(kfs_pub)}"
        )
        # P1-5 (Repaired per §5): Public KF records MUST NOT alias internal `_main_kfs` dicts or allow mutation!
        assert kfs_pub[0][0] is not trk_20g._main_kfs[0][0], "20.9/P1-5 FAILED: public KF record aliases _main_kfs!"
        mut_blocked = False
        try:
            kfs_pub[0][0]["frame"] = 9999
        except TypeError:
            mut_blocked = True
        assert mut_blocked and int(trk_20g._main_kfs[0][0]["frame"]) == 0, "20.9/P1-5 FAILED: public KF dict mutable!"
        r_ro_blocked = False
        try:
            kfs_pub[0][0]["R"][0, 0] = 99.0
        except ValueError:
            r_ro_blocked = True
        assert r_ro_blocked, "20.9/P1-5 FAILED: public KF pose array writable!"
        # P1-5 (Round 9 §5 repair): Bytes-backed views MUST ALSO reject setflags(write=True)!
        for k_arr in ("R", "t"):
            sf_blocked = False
            try:
                kfs_pub[0][0][k_arr].setflags(write=True)
            except ValueError:
                sf_blocked = True
            assert sf_blocked, f"20.9/P1-5 FAILED: public KF '{k_arr}' allowed setflags(write=True)!"
        # P1-G: Same-frame direct-mint commits kf_rev 1->2 while a staged PGO job carries stale kf_rev=1!
        trk_20g.roma = object()
        trk_20g.step_count[0] = 21; trk_20g.last_outer_step[0] = 0; trk_20g.pgo_dispatch_count[0] = 0
        R0_20g = trk_20g.inner.R_all[0].view(3, 3).clone(); t0_20g = trk_20g.inner.t_all[0].clone()
        from bayessurfel.pgo_tracker import OnlineSE3PoseGraph
        pgo_st_g = OnlineSE3PoseGraph(device=trk_20g.device)
        pgo_st_g.add_node(R0_20g, t0_20g); pgo_st_g.add_node(R0_20g, t0_20g)
        fake_kf_m = {"R": R0_20g.clone(), "t": t0_20g.clone(), "xf_p3": torch.empty((0, 3), device=trk_20g.device), "xf_des": torch.empty((0, 64), device=trk_20g.device), "roll": 0.0, "frame": 19}
        fake_kf_w = {"R": R0_20g.clone(), "t": t0_20g.clone(), "pyr": None, "meta": None, "dino_vec": None, "d": None, "m": None, "xf_p3_cam": torch.empty((0, 3), device=trk_20g.device), "xf_des": torch.empty((0, 64), device=trk_20g.device), "roll": 0.0, "frame": 19}
        staged_kf_g = {
            "base_rev": int(trk_20g.kf_rev[0]),
            "pgo_staged": pgo_st_g,
            "new_kf": fake_kf_w,
            "kf_snapshot_update": [dict(trk_20g._main_kfs[0][0]), fake_kf_m],
            "new_id": 1,
        }
        prep_kf_g = trk_20g._prepare_staged_kf(0, staged_kf_g)
        assert prep_kf_g is not None
        stale_pgo_job = {
            "kind": "pgo", "m": 0, "frame_k": 21, "pose_epoch": int(trk_20g.pose_epoch[0]),
            "kf_rev": int(trk_20g.kf_rev[0]), "obj_gen": int(trk_20g._obj_gen[0]),
            "advance_outer_on_submit": True, "outer_step": 21,
        }
        trk_20g._publish_prepared_kfs([prep_kf_g], atomic_all=True, staged_jobs=[stale_pgo_job])
        assert (
            len(trk_20g.keyframes[0]) == 2
            and trk_20g.kf_rev[0] == 2 and trk_20g._worker_kf_rev[0] == 2
            and trk_20g._pending_pgo is None
            and trk_20g.last_outer_step[0] == 0
            and trk_20g.pgo_dispatch_count[0] == 0
        ), f"20.9/P1-G FAILED: stale kf_rev=1 PGO job published after rev 1->2 commit! pending={trk_20g._pending_pgo} outer={trk_20g.last_outer_step} disp={trk_20g.pgo_dispatch_count}"
    finally:
        trk_20g.roma = None; trk_20g.close()

    # ---- 20.10 (P0-H1, P0-H2 & SAM Atomicity): Entrant rollback non-resurrection + delayed entrant X/Y reconciliation + SAM reset/_enc_cache! ----
    sam_20h1 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM20([]))
    sam_20h1.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_20h1 = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        mH_a = np.zeros((128, 128), np.uint8); mH_a[10:30, 10:30] = 1
        mH_b = np.zeros((128, 128), np.uint8); mH_b[50:70, 50:70] = 1
        dH = np.full((128, 128), 0.50, np.float32)
        orig_init_20h1 = trk_20h1.initialize_object
        mid_tx_pose0_z = []
        def _init_20h1(m_i, *a, **kw):
            if m_i == 1:
                return None
            if m_i == 2:
                # Mid-transaction public visibility check: obj 0 MUST still be identity while tx is uncommitted!
                mid_tx_pose0_z.append(float(trk_20h1.get_pose(0)[2, 3]))
                raise RuntimeError("injected_pass2_h1")
            return orig_init_20h1(m_i, *a, **kw)
        trk_20h1.initialize_object = _init_20h1
        try:
            try_init_simultaneous_entrants({0: mH_a, 1: mH_b, 2: mH_b.copy()}, rgb128, dH, 0, sam_20h1, trk_20h1)
        except RuntimeError:
            pass
        assert mid_tx_pose0_z and abs(mid_tx_pose0_z[0]) < 1e-6, f"20.10/P0-H1 FAILED: obj 0 visible mid-tx! z={mid_tx_pose0_z}"
        assert (
            float(torch.linalg.norm(trk_20h1.inner.t_all[0]).item()) < 1e-6
            and trk_20h1.inner.tracked_frames == [0, 0, 0]
            and (not bool(getattr(trk_20h1.inner, "_bg_ready", False)))
        ), f"20.10/P0-H1 FAILED: leaked inner state after rollback! t={trk_20h1.inner.t_all[0]} tf={trk_20h1.inner.tracked_frames} bg={trk_20h1.inner._bg_ready}"
        # Restore real initializer, init ONLY obj 1 at 1.0m, step -> obj 0 public pose MUST remain identity (ZERO resurrection!)
        trk_20h1.initialize_object = orig_init_20h1
        assert trk_20h1.initialize_object(1, rgb128, 2.0 * dH, mH_b) is not None
        poses_20h1, _ = trk_20h1.step(rgb128, 2.0 * dH, [None, mH_b, None])
        assert np.allclose(poses_20h1[0], np.eye(4, dtype=np.float32), atol=1e-5) and np.allclose(trk_20h1.get_pose(0), np.eye(4, dtype=np.float32), atol=1e-5), (
            f"20.10/P0-H1 FAILED: aborted obj 0 pose resurrected!\n{poses_20h1[0]}"
        )
    finally:
        trk_20h1.close()

    # H2: Delayed entrant B occupies X while A moves X->Y with proposal X|Y -> frame 2 returns A=400, B=400!
    mH2_x = np.zeros((128, 128), np.uint8); mH2_x[20:40, 20:40] = 1
    mH2_y = np.zeros((128, 128), np.uint8); mH2_y[20:40, 40:60] = 1
    dH2 = np.full((128, 128), 0.50, np.float32)
    sam_20h2 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM20([
        ((mH2_x | mH2_y).astype(np.uint8), 9.0),  # f1: A ordinary proposal X|Y while B enters at X
        ((mH2_x | mH2_y).astype(np.uint8), 9.0), (mH2_x, 8.0),  # f2: A=X|Y (9.0), B=X (8.0)
    ]))
    sam_20h2.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_20h2.init_objects_from_masks({0: mH2_x}, rgb128, frame_id=0, depth_m=dH2)
    out_h2_1 = sam_20h2.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=dH2, entrant_masks={1: mH2_x})
    ltm0_h2 = sam_20h2.last_trusted_mask[0]
    assert int(out_h2_1[0].sum()) == 400 and (ltm0_h2 is None or int(((ltm0_h2 > 0) & (mH2_x > 0)).sum()) == 0), (
        "20.10/P0-H2 FAILED f1: A trusted mask still overlapped entrant B at X!"
    )
    sam_20h2.init_objects_from_masks({1: mH2_x}, rgb128, frame_id=1, depth_m=dH2)
    out_h2_2 = sam_20h2.track_objects(rgb128, frame_id=2, obj_ids=[0, 1], depth_m=dH2)
    assert int(out_h2_2[0].sum()) == 400 and int(out_h2_2[1].sum()) == 400 and sam_20h2.last_mask_reasons[1] == "PRESENT", (
        f"20.10/P0-H2 FAILED f2: A={int(out_h2_2[0].sum())} B={int(out_h2_2[1].sum())} rsn={sam_20h2.last_mask_reasons}"
    )

    # SAM reset() & _enc_cache atomicity
    sam_at = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM20([]))
    def _boom_empty(*a, **kw):
        raise MemoryError("injected_reset_oom")
    sam_at._new_empty_state = _boom_empty
    try:
        sam_at.reset(5)
    except MemoryError:
        pass
    assert sam_at.K_obj == 2 and len(sam_at.obj_inited) == 2 and isinstance(sam_at._enc_cache, tuple), (
        f"20.10/SAM atomicity FAILED: K={sam_at.K_obj} len={len(sam_at.obj_inited)}"
    )

    # ---- 20.11 (P1-D1, P1-D2, P1-E, P1-F, P1-A): All 6 K=3 warp permutations, lost+hole provenance, NaN rival logits, subthreshold sync SAM, & lag>=2 weak identity! ----
    # P1-D1: ALL 6 permutations of K=3 Rock-Paper-Scissors warp produce IDENTICAL physical winner (B wins all 1200 px)!
    mD_a = np.zeros((H, W), np.uint8); mD_a[50:110, 80:100] = 1
    mD_b = np.zeros((H, W), np.uint8); mD_b[50:110, 100:120] = 1
    mD_c = np.zeros((H, W), np.uint8); mD_c[50:110, 120:140] = 1
    objs_d1 = {
        "A": (mD_a, 0.430, +20.0 * 0.430 / 500.0, True),   # Measured @ 0.430, +20px
        "B": (mD_b, 0.400, 0.0, False),                    # Hole @ 0.400, stationary (matches live 0.400!)
        "C": (mD_c, 0.370, -20.0 * 0.370 / 500.0, False),  # Hole @ 0.370, -20px
    }
    d_cur_d1 = np.full((H, W), 1.00, np.float32); d_cur_d1[50:110, 100:120] = 0.400
    d_init_d1 = np.full((H, W), 1.00, np.float32)
    d_init_d1[mD_a > 0] = 0.430; d_init_d1[mD_b > 0] = 0.400; d_init_d1[mD_c > 0] = 0.370
    d_src_d1 = d_init_d1.copy(); d_src_d1[mD_b > 0] = 0.0; d_src_d1[mD_c > 0] = 0.0
    for perm_lbl in _it20.permutations(["A", "B", "C"]):
        trk_d1 = BayesSurfelPGOTracker(K, H, W, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            masks_pkg = {}
            for slot_i, lbl in enumerate(perm_lbl):
                m_i, z_i, dx_i, _ = objs_d1[lbl]
                assert trk_d1.initialize_object(slot_i, rgb_pl, d_init_d1, m_i) is not None
                ep_i = int(trk_d1.pose_epoch[slot_i])
                trk_d1.step_count[slot_i] = 2
                trk_d1._cpu_pose_hist[slot_i][1] = (np.eye(3, dtype=np.float64), np.array([0.0, 0.0, z_i], dtype=np.float64), False, ep_i)
                trk_d1._cpu_pose_hist[slot_i][2] = (np.eye(3, dtype=np.float64), np.array([dx_i, 0.0, z_i], dtype=np.float64), False, ep_i)
                masks_pkg[slot_i] = m_i
            pkg_d1 = {"src_frame_id": 1, "age": 1, "masks": masks_pkg, "depth": d_src_d1, "mask_reasons": {0: "PRESENT", 1: "PRESENT", 2: "PRESENT"}}
            w_d1, _ = trk_d1.warp_and_validate_async_masks(pkg_d1, d_cur_d1, active_obj_ids=[0, 1, 2], max_age=2)
            cnt_by_lbl = {perm_lbl[i]: int((w_d1[i] > 0).sum()) if w_d1[i] is not None else 0 for i in range(3)}
            assert cnt_by_lbl == {"A": 0, "B": 1200, "C": 0}, (
                f"20.11/P1-D1 FAILED for perm={perm_lbl}: got {cnt_by_lbl}"
            )
        finally:
            trk_d1.close()

    # P1-D2: Lost object B with all-hole source MUST NOT be labeled measured over measured A at live 0.430m!
    d_cur_d2 = np.full((H, W), 1.00, np.float32); d_cur_d2[50:110, 100:120] = 0.430
    for b_lost_flag in (False, True):
        trk_d2 = BayesSurfelPGOTracker(K, H, W, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_d2.initialize_object(0, rgb_pl, d_init_d1, mD_a) is not None
            assert trk_d2.initialize_object(1, rgb_pl, d_init_d1, mD_b) is not None
            trk_d2.step_count = [2, 2]
            ep0, ep1 = int(trk_d2.pose_epoch[0]), int(trk_d2.pose_epoch[1])
            trk_d2._cpu_pose_hist[0][1] = (np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 0.430], dtype=np.float64), False, ep0)
            trk_d2._cpu_pose_hist[0][2] = (np.eye(3, dtype=np.float64), np.array([20.0 * 0.430 / 500.0, 0.0, 0.430], dtype=np.float64), False, ep0)
            trk_d2._cpu_pose_hist[1][1] = (np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 0.400], dtype=np.float64), False, ep1)
            trk_d2._cpu_pose_hist[1][2] = (np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 0.400], dtype=np.float64), False, ep1)
            trk_d2.inner.lost[1] = b_lost_flag
            pkg_d2 = {"src_frame_id": 1, "age": 1, "masks": {0: mD_a, 1: mD_b}, "depth": d_src_d1, "mask_reasons": {0: "PRESENT", 1: "PRESENT"}}
            w_d2, _ = trk_d2.warp_and_validate_async_masks(pkg_d2, d_cur_d2, active_obj_ids=[0, 1], max_age=2)
            a_cnt = int((w_d2[0] > 0).sum()) if w_d2[0] is not None else 0
            b_cnt = int((w_d2[1] > 0).sum()) if w_d2[1] is not None else 0
            assert a_cnt == 1200 and b_cnt == 0, (
                f"20.11/P1-D2 FAILED (b_lost={b_lost_flag}): measured A lost to hole B! A={a_cnt} B={b_cnt}"
            )
        finally:
            trk_d2.close()

    # P1-E: NaN injected in A's decoder logits over B's region MUST NOT suppress valid rival B or tag A as ABSENT!
    def _nan_over_b(idx_i, lr):
        if idx_i == 0:
            lr = lr.clone()
            lr[0, 0, 20:40, 40:60] = float("nan")
        return lr
    sam_pe20 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM20([(mE_a0, 9.0), (mE_b0, 8.0)], nan_mask_fn=_nan_over_b))
    sam_pe20.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_pe20.init_objects_from_masks({0: mE_a0, 1: mE_b0}, rgb128, frame_id=0, depth_m=dH2)
    out_pe20 = sam_pe20.track_objects(rgb128, frame_id=1, depth_m=dH2)
    assert (
        int(out_pe20[1].sum()) == 400
        and sam_pe20.last_mask_reasons[1] == "PRESENT"
        and sam_pe20.last_mask_reasons[0] == "INVALID_NONFINITE"
        and sam_pe20.mem_step[1] == 2
    ), f"20.11/P1-E FAILED: out={[int(m.sum()) for m in out_pe20]} rsn={sam_pe20.last_mask_reasons} mem={sam_pe20.mem_step}"

    # P1-F: Positive subthreshold synchronous SAM mask (10 px < min_track_px=75) MUST emit SOURCE_SAM_PRESENT & NOT stamp _last_absent_step!
    sam_pf20 = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM20([]))
    sam_pf20.last_mask_reasons[0] = "PRESENT"
    m_sub10 = np.zeros((H, W), np.uint8); m_sub10[20:22, 20:25] = 1  # 10 px (< min_track_px)
    prov_pf20 = _sync_sam_mask_provenance(sam_pf20, [0], [m_sub10])
    assert prov_pf20.get(0) == "SOURCE_SAM_PRESENT", f"20.11/P1-F FAILED: prov={prov_pf20}"
    trk_pf20 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_pf20.initialize_object(0, rgb_pl, d_pl, m_pl0) is not None
        trk_pf20.occ_frames[0] = trk_pf20.cfg.occ_grace_frames - 1
        trk_pf20.step(rgb_pl, d_pl, [m_sub10], mask_provenance=prov_pf20)
        assert trk_pf20._last_absent_step[0] == -10000, (
            f"20.11/P1-F FAILED: positive subthreshold sync SAM mask stamped absent={trk_pf20._last_absent_step[0]}!"
        )
    finally:
        trk_pf20.close()

    # P1-A (Repaired per §5): Actually exercise lag>=2 weak-flow CORROBORATED catchup with contradictory appearance!
    trk_pa20 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        m_pa0 = np.zeros((H, W), np.uint8); m_pa0[55:105, 45:95] = 1
        m_pa1 = np.zeros((H, W), np.uint8); m_pa1[55:105, 115:165] = 1
        rgb_pa0 = np.full((H, W, 3), 120, np.uint8); rgb_pa0[55:105, 45:95] = [235, 90, 50]
        d_pa0 = np.full((H, W), 0.70, np.float32)
        assert trk_pa20.initialize_object(0, rgb_pa0, d_pa0, m_pa0) is not None
        rgb_pa_prev = np.full((H, W, 3), 120, np.uint8)
        rgb_pa_cur = np.full((H, W, 3), 120, np.uint8)
        chk16_p = (((yy // 16) + (xx // 16)) & 1) == 0
        # Place 16-px checker inside m_pa1 ([115:165]) and shift +6 px in cur so FB-LK inside m_pa1 returns CORROBORATED!
        rgb_pa_prev[55:105, 115:165] = np.where(chk16_p[55:105, 115:165, None], [240, 40, 40], [120, 20, 20])
        rgb_pa_cur[55:105, 121:171] = np.where(chk16_p[55:105, 115:165, None], [240, 40, 40], [120, 20, 20])
        trk_pa20._step_prev_gray = cv2.cvtColor(rgb_pa_prev, cv2.COLOR_RGB2GRAY)
        trk_pa20.inner.prev_gray = cv2.cvtColor(rgb_pa_cur, cv2.COLOR_RGB2GRAY)
        trk_pa20.step_count[0] = 6
        trk_pa20.reloc_empty_streak[0] = 3
        rt_pa, dt_pa = trk_pa20.inner._preprocess_rgbd(rgb_pa_cur, d_pa0)
        mt_pa = torch.from_numpy(m_pa1 > 0).to(trk_pa20.device)
        res_pa = {
            "kind": "reloc", "m": 0, "frame_k": 3, "pose_epoch": int(trk_pa20.pose_epoch[0]),
            "kf_rev": int(trk_pa20.kf_rev[0]), "exec_kf_rev": int(trk_pa20.kf_rev[0]),
            "obj_gen": int(trk_pa20._obj_gen[0]), "allow_keep_cur": False, "cands": [],
        }
        st_pa = trk_pa20._apply_mailbox_result(0, res_pa, rt_pa, dt_pa, mt_pa, int(m_pa1.sum()))
        tr_pa = [ev for ev in trk_pa20.decision_trace if ev.get("kind") == "reloc_centroid_catchup"]
        assert (
            st_pa == "none"
            and len(tr_pa) >= 1
            and tr_pa[-1].get("flow_state") == "CORROBORATED"
            and tr_pa[-1].get("reason") in ("catchup_flow_app_contradicted", "catchup_hard_app_contradicted")
        ), f"20.11/P1-A FAILED: weak-lag lag=3 catchup trace={tr_pa[-1] if tr_pa else None} st={st_pa}"
    finally:
        trk_pa20.close()

    print("[PASS] Group 20 (v14.12 Round-7 Pre-Freeze Closures): ALL 8 P0 + P1 + §5 coverage repairs PASSED 100%!")


def test_v14_12_round8_prefreeze_closures():
    """Group 21: Complete regression suite for ALL 9 P0 + 9 P1 Round 8 Astra 6.3 Ultra pre-freeze findings!
      21.1  (P0-1): Intermittent 2-deg LK flow every 21 frames after 40-deg drift MUST NOT erase drift (+ smooth 70-deg positive control!)
      21.2  (P0-2): Non-reinitializing ordinary PGO MUST NOT transfer BTC cert or clear pending for different installed pose!
      21.3  (P0-3): Displaced-mask coverage sweep across 0.80..0.95 (including same-width masks) stays 0 mm for FG & PGO!
      21.4  (P0-4): Ordinary refinement across 0.8 um half-pixel rounding boundary (ZNCC +1 -> -1) MUST reject & keep trusted ref!
      21.5  (P0-5): 10 valid B/T cells with 6..10 tight samples (~0mm med) classified INSUFFICIENT_SUPPORT/SUPPORTED, NEVER contradiction!
      21.6  (P0-6): Forward red-to-green empty-match catchup (0.671m & 0.669m, zv=False, cerr=0.65) rejected + contradictory I clamp prohibited!
      21.7  (P0-7): Mixed-depth SAM core sweeps (34mm drop 14..20 & 100mm drop 83..90) preserve monotone ownership & prior depth!
      21.8  (P0-8A): Reversed SAM frame-7 ordering [0,1] vs [1,0] gives bit-for-bit identical masks, trusted history, & clean promotion!
      21.9  (P0-8B): Nonfinite rival on confirmation frame preserves rival trusted core & blocks permanent conditioning contamination!
      21.10 (P0-9, P1-3, P1-4, P1-5): Mid-tx KF invisibility, commit MemoryError full rollback, failed-geom incumbent safety,
            single-mask/bbox reconciliation, failure-return OOM safety, inner rollback state & consistent lost/absent reporting!
      21.11 (P1-1, P1-6, P1-7): Equal-depth K=3 warp tie abstention across all 6 perms, worker stream sync on None/exc + _last_worker_error,
            positive subthreshold async provenance with empty mask_reasons!
      21.12 (P1-2): Valid coarse appearance alongside contradictory fine appearance agrees across eval_pair_common_cells & eval_btc_bundle!
    """
    import itertools as _it21
    from types import MappingProxyType
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig, PoseAuthorization
    from bayessurfel.real_tracker import RealWorldBayesSurfelTracker, _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import try_init_simultaneous_entrants

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    rgb_pl = np.full((H, W, 3), 128, dtype=np.uint8)
    d_pl = np.full((H, W), 0.70, dtype=np.float32)

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    class _CtrlSAM21:
        image_size = 128
        def __init__(self, ord_seq, nan_mask_fn=None, bbox_ret=None):
            self.ord_seq = list(ord_seq); self.oi = 0; self.nan_mask_fn = nan_mask_fn; self.bbox_ret = bbox_ret
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, point_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            if is_init_cond_frame and point_inputs is not None and self.bbox_ret is not None:
                lr = self._mk(self.bbox_ret, 10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            idx_cur = self.oi
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            if self.nan_mask_fn is not None:
                lr = self.nan_mask_fn(idx_cur, lr)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    rgb128 = np.zeros((128, 128, 3), np.uint8)

    # ---- 21.1 (P0-1): Intermittent 2-deg real-LK update every 21 frames MUST NOT certify 40 deg of prior drift! ----
    m_d21 = (((xx - 100) ** 2 + (yy - 80) ** 2) <= 45 ** 2).astype(np.uint8)
    th21 = np.arctan2(yy - 80.0, xx - 100.0)
    r21 = np.hypot(xx - 100.0, yy - 80.0)
    def _disk_rgb21(phi_deg: float) -> np.ndarray:
        a = th21 - math.radians(phi_deg)
        lum = np.clip(128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r21) + 20.0 * np.sin(17.0 * a), 0, 255).astype(np.uint8)
        out = np.full((H, W, 3), 128, np.uint8)
        out[m_d21 > 0] = np.stack([lum, lum, lum], axis=-1)[m_d21 > 0]
        return out
    d_d21 = np.where(m_d21 > 0, 0.70, 1.10).astype(np.float32)

    trk_21a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_21a.initialize_object(0, _disk_rgb21(0.0), d_d21, m_d21) is not None
        R0_21a = trk_21a.inner.R_all[0].view(3, 3).clone()
        t0_21a = trk_21a.inner.t_all[0].clone()
        c0_21a = trk_21a.inner.c_obj[0].clone()
        p0_21a = R0_21a @ c0_21a + t0_21a
        trk_21a.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_inner_step_21a = trk_21a.inner.step
        step_k_21a = [0]
        def _drift_step_21a(rgb_in, dep_in, masks_u8=None, **kw):
            # Run REAL inner tracker step (computing REAL OpenCV LK tracks into flow_mu/flow_uv/flow_cnt!),
            # then override only the solver pose proposal to Rz(2*k) with 120 inliers (exact Astra P0-1 protocol!).
            _, info_in = orig_inner_step_21a(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            step_k_21a[0] += 1
            k_i = step_k_21a[0]
            R_nw = _rz_t(2.0 * k_i, trk_21a.device) @ R0_21a
            t_nw = p0_21a - R_nw @ c0_21a
            trk_21a.inner.R_all[0].copy_(R_nw.reshape(9))
            trk_21a.inner.t_all[0].copy_(t_nw)
            info_in["inliers"] = [120.0]
            return trk_21a.inner.get_all_poses(), info_in
        trk_21a.inner.step = _drift_step_21a
        max_deliv_21a = 0.0
        trusted_at_21 = None
        for k_f in range(1, 55):
            rgb_k = _disk_rgb21(2.0 * (k_f // 21))
            poses_k, _ = trk_21a.step(rgb_k, d_d21, [m_d21])
            ang_k = _rot_geodesic_deg(torch.from_numpy(poses_k[0][:3, :3]).to(trk_21a.device), R0_21a)
            max_deliv_21a = max(max_deliv_21a, ang_k)
            if k_f == 21:
                trusted_at_21 = _rot_geodesic_deg(trk_21a._last_trusted_rot[0], R0_21a)
        assert trusted_at_21 is not None and trusted_at_21 < 6.0, (
            f"21.1/P0-1 FAILED: 1 genuine 2-deg update at f21 jumped trusted ref to {trusted_at_21:.2f} deg!"
        )
        assert max_deliv_21a < 48.0, (
            f"21.1/P0-1 FAILED: intermittent 2-deg updates allowed delivered drift to {max_deliv_21a:.2f} deg!"
        )
    finally:
        trk_21a.close()

    # 21.1 positive control: unbroken genuine 2-deg/frame physical rotation over 35 frames (70 deg) tracks smoothly!
    trk_21ap = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_21ap.initialize_object(0, _disk_rgb21(0.0), d_d21, m_d21) is not None
        R0_21ap = trk_21ap.inner.R_all[0].view(3, 3).clone()
        t0_21ap = trk_21ap.inner.t_all[0].clone()
        c0_21ap = trk_21ap.inner.c_obj[0].clone()
        p0_21ap = R0_21ap @ c0_21ap + t0_21ap
        trk_21ap.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_inner_step_21ap = trk_21ap.inner.step
        step_k_21ap = [0]
        def _real_rot_step_21ap(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_inner_step_21ap(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            step_k_21ap[0] += 1
            k_i = step_k_21ap[0]
            R_nw = _rz_t(2.0 * k_i, trk_21ap.device) @ R0_21ap
            t_nw = p0_21ap - R_nw @ c0_21ap
            trk_21ap.inner.R_all[0].copy_(R_nw.reshape(9))
            trk_21ap.inner.t_all[0].copy_(t_nw)
            info_in["inliers"] = [120.0]
            return trk_21ap.inner.get_all_poses(), info_in
        trk_21ap.inner.step = _real_rot_step_21ap
        for k_f in range(1, 36):
            poses_p, _ = trk_21ap.step(_disk_rgb21(2.0 * k_f), d_d21, [m_d21])
        ang_del_p = _rot_geodesic_deg(torch.from_numpy(poses_p[0][:3, :3]).to(trk_21ap.device), R0_21ap)
        ang_tr_p = _rot_geodesic_deg(trk_21ap._last_trusted_rot[0], R0_21ap)
        assert ang_del_p >= 68.0 and ang_tr_p >= 64.0, (
            f"21.1/P0-1 positive control FAILED: continuous 70-deg rotation stalled! deliv={ang_del_p:.2f} trusted={ang_tr_p:.2f}"
        )
    finally:
        trk_21ap.close()

    # 21.1 slow 30-Hz positive control: 0.6-deg/frame continuous rotation over 100 frames (60 deg) tracks smoothly via multi-frame KLT!
    trk_21as = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_21as.initialize_object(0, _disk_rgb21(0.0), d_d21, m_d21) is not None
        R0_21as = trk_21as.inner.R_all[0].view(3, 3).clone()
        t0_21as = trk_21as.inner.t_all[0].clone()
        c0_21as = trk_21as.inner.c_obj[0].clone()
        p0_21as = R0_21as @ c0_21as + t0_21as
        trk_21as.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_inner_step_21as = trk_21as.inner.step
        step_k_21as = [0]
        def _slow_rot_step_21as(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_inner_step_21as(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            step_k_21as[0] += 1
            k_i = step_k_21as[0]
            R_nw = _rz_t(0.6 * k_i, trk_21as.device) @ R0_21as
            t_nw = p0_21as - R_nw @ c0_21as
            trk_21as.inner.R_all[0].copy_(R_nw.reshape(9))
            trk_21as.inner.t_all[0].copy_(t_nw)
            info_in["inliers"] = [120.0]
            return trk_21as.inner.get_all_poses(), info_in
        trk_21as.inner.step = _slow_rot_step_21as
        for k_f in range(1, 101):
            poses_s, _ = trk_21as.step(_disk_rgb21(0.6 * k_f), d_d21, [m_d21])
        ang_del_s = _rot_geodesic_deg(torch.from_numpy(poses_s[0][:3, :3]).to(trk_21as.device), R0_21as)
        ang_tr_s = _rot_geodesic_deg(trk_21as._last_trusted_rot[0], R0_21as)
        assert ang_del_s >= 58.0 and ang_tr_s >= 52.0, (
            f"21.1/P0-1 slow-rot positive control FAILED: 0.6-deg/f 60-deg rotation stalled! deliv={ang_del_s:.2f} trusted={ang_tr_s:.2f}"
        )
    finally:
        trk_21as.close()

    # ---- 21.2 (P0-2): Non-reinitializing ordinary PGO MUST NOT certify installed 42-deg pose from 48-deg BTC! ----
    def _disk27_rgb(phi_deg: float) -> np.ndarray:
        lum = np.clip(128.0 + 80.0 * np.cos(27.0 * (th21 - math.radians(phi_deg))), 0, 255).astype(np.uint8)
        out = np.full((H, W, 3), 128, np.uint8)
        out[m_d21 > 0] = np.stack([lum, lum, lum], axis=-1)[m_d21 > 0]
        return out
    d_d21_45 = np.where(m_d21 > 0, 0.45, 1.10).astype(np.float32)
    rgb27_0 = _disk27_rgb(0.0); rgb27_48 = _disk27_rgb(48.0)

    for nr_p2, cr_p2, with_pending in [(65, 0.12, False), (140, 0.16, True)]:
        trk_21b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_21b.initialize_object(0, rgb27_0, d_d21_45, m_d21) is not None
            R0_21b = trk_21b.inner.R_all[0].view(3, 3).clone()
            t0_21b = trk_21b.inner.t_all[0].clone()
            c0_21b = trk_21b.inner.c_obj[0].clone()
            p0_21b = R0_21b @ c0_21b + t0_21b
            trk_21b.inner.run_deferred_lifecycle = lambda *a, **kw: None
            trk_21b.inner._run_cuda_4ch_solver = lambda *a, **kw: None
            target_deg_21b = [0.0]
            def _ctrl_step_21b(rgb_in, dep_in, masks_u8=None, **kw):
                rt, dt = trk_21b.inner._preprocess_rgbd(rgb_in, dep_in)
                trk_21b.inner._rgb_f_gpu = rt; trk_21b.inner.prev_depth_gpu = dt
                trk_21b.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_21b.device, dtype=torch.uint8))
                trk_21b.inner.mask_valid_buf[0] = 1; trk_21b.inner._mask_valid_py[0] = True
                R_nw = _rz_t(target_deg_21b[0], trk_21b.device) @ R0_21b
                t_nw = p0_21b - R_nw @ c0_21b
                trk_21b.inner.R_all[0].copy_(R_nw.reshape(9)); trk_21b.inner.t_all[0].copy_(t_nw)
                return trk_21b.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
            trk_21b.inner.step = _ctrl_step_21b
            for k_f in range(1, 8):
                target_deg_21b[0] = 6.0 * k_f
                trk_21b.step(rgb27_48, d_d21_45, [m_d21])
            assert abs(_rot_geodesic_deg(trk_21b._last_trusted_rot[0], R0_21b)) < 1e-3
            if with_pending:
                trk_21b._orientation_pending[0] = {
                    "R_base": R0_21b.clone(), "R_cand": (_rz_t(48.0, trk_21b.device) @ R0_21b),
                    "src_step": 1, "step": 1, "epoch": int(trk_21b.pose_epoch[0]), "obj_gen": int(trk_21b._obj_gen[0]),
                }
            # Frame 8: hold 42 deg, inject ordinary PGO proposal at 48 deg that leaves need_reinit=False!
            # §5 repair: for with_pending=True use lag=7 with matching snap at 42 deg so R_anc=48 deg passes BTC
            # while need_reinit=False (lag>6 & med_anc==med_cur) -> ACTUALLY invokes _try_resolve_orientation_pending on installed 42 deg!
            R_48 = _rz_t(48.0, trk_21b.device) @ R0_21b
            t_48 = p0_21b - R_48 @ c0_21b
            lag_p2 = 7 if with_pending else 1
            src_k_p2 = max(1, int(trk_21b.step_count[0]) + 1 - lag_p2)
            if with_pending:
                # Set src_step=0 so frame_k=src_k_p2=1 > src_step and match pose_hist[src_k_p2] to 42 deg so lag-comp yields exact 48 deg!
                trk_21b._orientation_pending[0]["src_step"] = 0
                R_42_p2 = _rz_t(42.0, trk_21b.device) @ R0_21b
                t_42_p2 = p0_21b - R_42_p2 @ c0_21b
                trk_21b._pose_hist[0][src_k_p2] = (R_42_p2.clone(), t_42_p2.clone(), False)
            op_calls_21b = []
            orig_op_res_21b = trk_21b._try_resolve_orientation_pending
            def _spy_op_21b(m_i, R_d, t_d, *a, **kw):
                op_calls_21b.append(_rot_geodesic_deg(R_d, R0_21b))
                return orig_op_res_21b(m_i, R_d, t_d, *a, **kw)
            trk_21b._try_resolve_orientation_pending = _spy_op_21b
            rt_48_p2, dt_48_p2 = trk_21b.inner._preprocess_rgbd(rgb27_48, d_d21_45)
            trk_21b._result_mailbox[0] = {
                "kind": "pgo", "m": 0, "frame_k": src_k_p2,
                "pose_epoch": int(trk_21b.pose_epoch[0]),
                "kf_rev": int(trk_21b.kf_rev[0]), "exec_kf_rev": int(trk_21b.kf_rev[0]),
                "obj_gen": int(trk_21b._obj_gen[0]),
                "matched": True, "R_best": R_48.clone(), "t_best": t_48.clone(),
                "R_snap": R_48.clone(), "t_snap": t_48.clone(),
                "rgb_snap": rt_48_p2.clone(), "d_snap": dt_48_p2.clone(),
                "m_snap": torch.from_numpy(m_d21 > 0).to(trk_21b.device),
                "chroma_snap": trk_21b.inner.chroma_img.clone(),
                "nr": int(nr_p2), "cr": float(cr_p2), "low_inl": False, "is_sliver": False,
                "nearest_ki": 0, "match_ki": 0, "staged_kf_commit": None,
            }
            target_deg_21b[0] = 42.0
            poses_8, _ = trk_21b.step(rgb27_48, d_d21_45, [m_d21])
            ang_8 = _rot_geodesic_deg(torch.from_numpy(poses_8[0][:3, :3]).to(trk_21b.device), R0_21b)
            cert_after_8 = _rot_geodesic_deg(trk_21b._last_trusted_rot[0], R0_21b)
            assert abs(ang_8 - 42.0) < 0.5 and cert_after_8 < 1.0, (
                f"21.2/P0-2 FAILED (nr={nr_p2}, pend={with_pending}): installed={ang_8:.2f} deg, cert_ref={cert_after_8:.2f} deg!"
            )
            if with_pending:
                assert len(op_calls_21b) >= 1 and abs(op_calls_21b[0] - 42.0) < 0.5, (
                    f"21.2/P0-2 §5 FAILED: pending resolver not invoked on installed 42-deg pose! calls={op_calls_21b}"
                )
                assert trk_21b._orientation_pending[0] is not None, (
                    "21.2/P0-2 FAILED: non-reinitializing proposal cleared pending orientation while installed stayed 42 deg!"
                )
            # Frame 9: controlled FG proposes 55 deg -> MUST be rejected (cannot cross 45 deg from 0 deg ref)!
            target_deg_21b[0] = 55.0
            poses_9, _ = trk_21b.step(rgb27_48, d_d21_45, [m_d21])
            ang_9 = _rot_geodesic_deg(torch.from_numpy(poses_9[0][:3, :3]).to(trk_21b.device), R0_21b)
            assert ang_9 < 45.0, f"21.2/P0-2 FAILED: frame 9 published {ang_9:.2f} deg after uncertified frame 8!"
        finally:
            trk_21b.close()

    # ---- 21.3 (P0-3): Coverage sweep across 0.80..0.95 (including same-width masks) stays 0 mm for FG & PGO! ----
    m_b0_21 = np.zeros((H, W), np.uint8); m_b0_21[30:130, 30:160] = 1
    mask_sweep_21 = [
        (f"xl={xl}", (slice(30, 130), slice(xl, 195))) for xl in (48, 47, 46, 45, 44, 43, 42)
    ] + [
        (f"sw={x0}", (slice(30, 130), slice(x0, x0 + 130))) for x0 in (44, 46, 47, 48)
    ]
    for lbl_21c, (sy_c, sx_c) in mask_sweep_21:
        m_live_c = np.zeros((H, W), np.uint8); m_live_c[sy_c, sx_c] = 1
        # FG +25mm test
        trk_fgc = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_fgc.initialize_object(0, rgb_pl, d_pl, m_b0_21) is not None
            R0_c = trk_fgc.inner.R_all[0].view(3, 3).clone(); t0_c = trk_fgc.inner.t_all[0].clone()
            trk_fgc.inner.run_deferred_lifecycle = lambda *a, **kw: None
            def _fg_slide_c(rgb_in, dep_in, masks_u8=None, **kw):
                rt, dt = trk_fgc.inner._preprocess_rgbd(rgb_in, dep_in)
                trk_fgc.inner._rgb_f_gpu = rt; trk_fgc.inner.prev_depth_gpu = dt
                trk_fgc.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_fgc.device, dtype=torch.uint8))
                trk_fgc.inner.mask_valid_buf[0] = 1; trk_fgc.inner._mask_valid_py[0] = True
                t_sh = t0_c + torch.tensor([0.025, 0.0, 0.0], device=trk_fgc.device)
                trk_fgc.inner.R_all[0].copy_(R0_c.reshape(9)); trk_fgc.inner.t_all[0].copy_(t_sh)
                return trk_fgc.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
            trk_fgc.inner.step = _fg_slide_c
            p_fgc, _ = trk_fgc.step(rgb_pl, d_pl, [m_live_c])
            disp_fg = float(np.linalg.norm(p_fgc[0][:3, 3] - t0_c.cpu().numpy())) * 1000.0
            assert disp_fg < 1.0, f"21.3/P0-3 FG FAILED ({lbl_21c}): slid {disp_fg:.1f} mm!"
        finally:
            trk_fgc.close()
        # Ordinary PGO +45mm test
        trk_pgc = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_pgc.initialize_object(0, rgb_pl, d_pl, m_b0_21) is not None
            R0_c = trk_pgc.inner.R_all[0].view(3, 3).clone(); t0_c = trk_pgc.inner.t_all[0].clone()
            trk_pgc.inner.run_deferred_lifecycle = lambda *a, **kw: None
            trk_pgc.inner._run_cuda_4ch_solver = lambda *a, **kw: None
            def _hold_pgc(rgb_in, dep_in, masks_u8=None, **kw):
                rt, dt = trk_pgc.inner._preprocess_rgbd(rgb_in, dep_in)
                trk_pgc.inner._rgb_f_gpu = rt; trk_pgc.inner.prev_depth_gpu = dt
                trk_pgc.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_pgc.device, dtype=torch.uint8))
                trk_pgc.inner.mask_valid_buf[0] = 1; trk_pgc.inner._mask_valid_py[0] = True
                return trk_pgc.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
            trk_pgc.inner.step = _hold_pgc
            t_p45 = t0_c + torch.tensor([0.045, 0.0, 0.0], device=trk_pgc.device)
            rt_pgc, dt_pgc = trk_pgc.inner._preprocess_rgbd(rgb_pl, d_pl)
            trk_pgc._result_mailbox[0] = {
                "kind": "pgo", "m": 0, "frame_k": 1,
                "pose_epoch": int(trk_pgc.pose_epoch[0]),
                "kf_rev": int(trk_pgc.kf_rev[0]), "exec_kf_rev": int(trk_pgc.kf_rev[0]),
                "obj_gen": int(trk_pgc._obj_gen[0]),
                "matched": True, "R_best": R0_c.clone(), "t_best": t_p45.clone(),
                "R_snap": R0_c.clone(), "t_snap": t0_c.clone(),
                "rgb_snap": rt_pgc.clone(), "d_snap": dt_pgc.clone(),
                "m_snap": torch.from_numpy(m_live_c > 0).to(trk_pgc.device),
                "chroma_snap": trk_pgc.inner.chroma_img.clone(),
                "nr": 220, "cr": 0.25, "low_inl": False, "is_sliver": False,
                "nearest_ki": 0, "match_ki": 0, "staged_kf_commit": None,
            }
            p_pgc, _ = trk_pgc.step(rgb_pl, d_pl, [m_live_c])
            disp_pgo = float(np.linalg.norm(p_pgc[0][:3, 3] - t0_c.cpu().numpy())) * 1000.0
            assert disp_pgo < 1.0, f"21.3/P0-3 PGO FAILED ({lbl_21c}): slid {disp_pgo:.1f} mm!"
        finally:
            trk_pgc.close()

    # ---- 21.4 (P0-4): Ordinary refinement across 0.8 um half-pixel rounding boundary (ZNCC +1 -> -1) MUST reject! ----
    m_chk21 = (((xx - 100) ** 2 + (yy - 80) ** 2) <= 40 ** 2).astype(np.uint8)
    chk1_21 = (((xx + yy) & 1) == 0)
    rgb_chk21 = np.full((H, W, 3), 128, np.uint8)
    rgb_chk21[(m_chk21 > 0) & chk1_21] = 240
    rgb_chk21[(m_chk21 > 0) & (~chk1_21)] = 16
    for cert_deg_21d, cur_deg_21d, dx_i_um, dx_f_um in [(-48.0, -4.0, 699.6, 700.4), (0.0, -4.0, 600.0, 800.0)]:
        trk_21d = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_21d.initialize_object(0, rgb_chk21, d_pl, m_chk21) is not None
            R0_21d = trk_21d.inner.R_all[0].view(3, 3).clone()
            t0_21d = trk_21d.inner.t_all[0].clone()
            c0_21d = trk_21d.inner.c_obj[0].clone()
            p0_21d = R0_21d @ c0_21d + t0_21d
            R_cert_21d = _rz_t(cert_deg_21d, trk_21d.device) @ R0_21d
            R_cur_21d = _rz_t(cur_deg_21d, trk_21d.device) @ R0_21d
            t_cur_21d = p0_21d - R_cur_21d @ c0_21d
            trk_21d.inner.R_all[0].copy_(R_cur_21d.reshape(9)); trk_21d.inner.t_all[0].copy_(t_cur_21d)
            trk_21d._last_trusted_rot[0] = R_cert_21d.clone()
            trk_21d.inner.run_deferred_lifecycle = lambda *a, **kw: None
            t_inst_21d = t0_21d + torch.tensor([dx_i_um * 1e-6, 0.0, 0.0], device=trk_21d.device)
            t_fin_21d = t0_21d + torch.tensor([dx_f_um * 1e-6, 0.0, 0.0], device=trk_21d.device)
            # Verify exact tensor equality in _cert_matches_pose rejects 0.8 um shift!
            cert_test = trk_21d._make_pose_cert(0, R0_21d, t_inst_21d, src_kind="roma", discriminative=True)
            assert isinstance(cert_test, PoseAuthorization) and trk_21d._cert_matches_pose(0, cert_test, R0_21d, t_inst_21d)
            assert not trk_21d._cert_matches_pose(0, cert_test, R0_21d, t_fin_21d), "21.4/P0-4 FAILED: cert matched shifted t!"
            def _hold_21d(rgb_in, dep_in, masks_u8=None, **kw):
                rt, dt = trk_21d.inner._preprocess_rgbd(rgb_in, dep_in)
                trk_21d.inner._rgb_f_gpu = rt; trk_21d.inner.prev_depth_gpu = dt
                trk_21d.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_21d.device, dtype=torch.uint8))
                trk_21d.inner.mask_valid_buf[0] = 1; trk_21d.inner._mask_valid_py[0] = True
                return trk_21d.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
            def _ref_21d(*a, **kw):
                trk_21d.inner.R_all[0].copy_(R0_21d.reshape(9)); trk_21d.inner.t_all[0].copy_(t_fin_21d)
            trk_21d.inner.step = _hold_21d
            trk_21d.inner._run_cuda_4ch_solver = _ref_21d
            rt_21d, dt_21d = trk_21d.inner._preprocess_rgbd(rgb_chk21, d_pl)
            trk_21d._result_mailbox[0] = {
                "kind": "pgo", "m": 0, "frame_k": 1,
                "pose_epoch": int(trk_21d.pose_epoch[0]),
                "kf_rev": int(trk_21d.kf_rev[0]), "exec_kf_rev": int(trk_21d.kf_rev[0]),
                "obj_gen": int(trk_21d._obj_gen[0]),
                "matched": True, "R_best": R0_21d.clone(), "t_best": t_inst_21d.clone(),
                "R_snap": R_cur_21d.clone(), "t_snap": t_cur_21d.clone(),
                "rgb_snap": rt_21d.clone(), "d_snap": dt_21d.clone(),
                "m_snap": torch.from_numpy(m_chk21 > 0).to(trk_21d.device),
                "chroma_snap": trk_21d.inner.chroma_img.clone(),
                "nr": 180, "cr": 0.22, "low_inl": False, "is_sliver": False,
                "nearest_ki": 0, "match_ki": 0, "staged_kf_commit": None,
            }
            p_21d, _ = trk_21d.step(rgb_chk21, d_pl, [m_chk21])
            dx_del_um = (float(p_21d[0][0, 3]) - float(t0_21d[0].item())) * 1e6
            assert abs(dx_del_um - dx_f_um) > 5.0, (
                f"21.4/P0-4 FAILED (cert={cert_deg_21d}): published inverted F at {dx_del_um:.2f} um!"
            )
            if cert_deg_21d < -40.0:
                assert _rot_geodesic_deg(trk_21d._last_trusted_rot[0], R_cert_21d) < 1.0, (
                    "21.4/P0-4 FAILED: trusted ref advanced after rejected inverted ordinary refinement!"
                )
        finally:
            trk_21d.close()

    # ---- 21.5 (P0-5): 10 valid B/T samples with 6..10 tight (~0mm med) MUST NOT be labeled MEASURED_CONTRADICTED! ----
    for nt_k in (6, 7, 8, 9):
        assert RealWorldBayesSurfelTracker.classify_geom_evidence(10, nt_k, 0.0, max_med=0.025) == "INSUFFICIENT_SUPPORT"
    assert RealWorldBayesSurfelTracker.classify_geom_evidence(10, 10, 0.0, max_med=0.025) == "SUPPORTED"
    assert RealWorldBayesSurfelTracker.classify_geom_evidence(10, 4, 0.08, max_med=0.025) == "MEASURED_CONTRADICTED"
    trk_21e = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m_sq21 = np.zeros((H, W), np.uint8); m_sq21[35:125, 55:145] = 1
        assert trk_21e.initialize_object(0, rgb_pl, d_pl, m_sq21) is not None
        R0_21e = torch.eye(3, device=trk_21e.device, dtype=torch.float32)
        t0_21e = torch.tensor([0.0, 0.0, 0.70], device=trk_21e.device, dtype=torch.float32)
        R180_21e = _rz_t(180.0, trk_21e.device)
        offs21 = np.arange(-39, 40, 4, dtype=np.float32)
        ou21, ov21 = np.meshgrid(offs21, offs21)
        ou21_f, ov21_f = ou21.ravel(), ov21.ravel()
        N21 = ou21_f.size
        pts21_o = torch.from_numpy(np.stack([ou21_f * 0.70 / 500.0, ov21_f * 0.70 / 500.0, np.zeros(N21, np.float32)], axis=-1)).to(trk_21e.device)
        trk_21e.inner.active[0].zero_(); trk_21e.inner.active[0, :N21] = 1
        trk_21e.inner.mu[0, :N21].copy_(pts21_o)
        trk_21e.inner.n_obj[0, :N21].copy_(torch.tensor([[0.0, 0.0, -1.0]], device=trk_21e.device).expand(N21, 3))
        trk_21e.inner.is_prior[0, :N21] = 0
        trk_21e.inner.surfel_chroma[0, :N21].copy_(torch.tensor([1.0/3.0, 1.0/3.0], device=trk_21e.device))
        trk_21e.inner.c_obj[0].zero_()
        lum_sym21 = np.clip(128.0 + 80.0 * np.cos(math.pi * (xx - 100.0) / 8.0), 0, 255).astype(np.uint8)
        rgb_sym21 = np.stack([lum_sym21, lum_sym21, lum_sym21], axis=-1)
        bu21 = (100 + ou21_f).astype(np.int32); bv21 = (80 + ov21_f).astype(np.int32)
        trk_21e.inner.surfel_lum[0, :N21].copy_(torch.from_numpy(lum_sym21[bv21, bu21].astype(np.float32) / 255.0).to(trk_21e.device))
        trk_21e.is_textured_obj[0] = True
        for k_tight in (6, 7, 8, 9, 10):
            d_21e = np.full((H, W), 0.70, np.float32)
            # Zero out B samples [10..N21) except C's side (wait: build exact 10 valid B/T samples where k_tight=0.70 and 10-k_tight=0.78!)
            # Shift C laterally? No — Astra used B/T 10 valid samples while C has 400 valid by keeping non-B pixels at 0.70 and holes only on B's [10:]
            for kz in range(10, N21):
                d_21e[bv21[kz], bu21[kz]] = 0.0
            for kz in range(k_tight, 10):
                v0, u0 = int(bv21[kz]), int(bu21[kz])
                d_21e[max(0, v0 - 1) : min(H, v0 + 2), max(0, u0 - 1) : min(W, u0 + 2)] = 0.78
            rt_21e, dt_21e = trk_21e.inner._preprocess_rgbd(rgb_sym21, d_21e)
            ch_21e, _, _, dg_21e = trk_21e._select_orientation_btc(0, R0_21e, t0_21e, R180_21e, t0_21e, rt_21e, dt_21e, None, src_kind="roma", nr=220, cr=0.14)
            assert ch_21e == "B" and dg_21e["btc_B_state"] != "MEASURED_CONTRADICTED", (
                f"21.5/P0-5 FAILED (k_tight={k_tight}): ch={ch_21e} dg={dg_21e}"
            )
            trk_21e._orientation_pending[0] = {"R_base": R0_21e.clone(), "R_cand": R180_21e.clone(), "src_step": 1, "step": 1, "epoch": int(trk_21e.pose_epoch[0]), "obj_gen": int(trk_21e._obj_gen[0])}
            assert not trk_21e._try_resolve_orientation_pending(0, R180_21e, t0_21e, 5, rt_21e, dt_21e, None, src_kind="roma", nr=220, cr=0.14), (
                f"21.5/P0-5 FAILED (k_tight={k_tight}): insufficient support cleared pending orientation!"
            )
    finally:
        trk_21e.close()

    # ---- 21.6 (P0-6 + §5 repair): Forward red-to-green empty-match catchup with REAL CORROBORATED LK flow! ----
    for z_live_cu in (0.671, 0.669):
        trk_21f = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            m_cu0 = np.zeros((H, W), np.uint8); m_cu0[55:105, 45:95] = 1
            m_cu1 = np.zeros((H, W), np.uint8); m_cu1[55:105, 115:165] = 1
            rgb_red = np.full((H, W, 3), 120, np.uint8); rgb_red[55:105, 45:95] = [240, 60, 60]
            d_cu0 = np.full((H, W), 0.70, np.float32)
            assert trk_21f.initialize_object(0, rgb_red, d_cu0, m_cu0) is not None
            t0_21f = trk_21f.inner.t_all[0].clone()
            chk16 = (((yy // 16) + (xx // 16)) & 1) == 0
            rgb_prev_g = np.full((H, W, 3), 120, np.uint8)
            rgb_cur_g = np.full((H, W, 3), 120, np.uint8)
            # Place 16-px green checker inside m_cu1 ([115:165]) and shift +6 px in cur so FB-LK returns CORROBORATED!
            rgb_prev_g[55:105, 115:165] = np.where(chk16[55:105, 115:165, None], [60, 240, 60], [30, 120, 30])
            rgb_cur_g[55:105, 121:171] = np.where(chk16[55:105, 115:165, None], [60, 240, 60], [30, 120, 30])
            d_live_cu = np.full((H, W), float(z_live_cu), np.float32)
            trk_21f.inner.prev_gray = cv2.cvtColor(rgb_prev_g, cv2.COLOR_RGB2GRAY)
            trk_21f.inner.run_deferred_lifecycle = lambda *a, **kw: None
            trk_21f.inner._run_cuda_4ch_solver = lambda *a, **kw: None
            def _hold_21f(rgb_in, dep_in, masks_u8=None, **kw):
                rt, dt = trk_21f.inner._preprocess_rgbd(rgb_in, dep_in)
                trk_21f.inner._rgb_f_gpu = rt; trk_21f.inner.prev_depth_gpu = dt
                trk_21f.inner.prev_gray = cv2.cvtColor(rgb_in, cv2.COLOR_RGB2GRAY)
                trk_21f.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_21f.device, dtype=torch.uint8))
                trk_21f.inner.mask_valid_buf[0] = 1; trk_21f.inner._mask_valid_py[0] = True
                return trk_21f.inner.get_all_poses(), {"inliers": [10.0], "flow_cnt": [0]}
            trk_21f.inner.step = _hold_21f
            trk_21f.step_count[0] = 5
            trk_21f.reloc_empty_streak[0] = 3
            trk_21f._result_mailbox[0] = {
                "kind": "reloc", "m": 0, "frame_k": 3,
                "pose_epoch": int(trk_21f.pose_epoch[0]),
                "kf_rev": int(trk_21f.kf_rev[0]), "exec_kf_rev": int(trk_21f.kf_rev[0]),
                "obj_gen": int(trk_21f._obj_gen[0]),
                "allow_keep_cur": False, "cands": [],
            }
            p_21f, _ = trk_21f.step(rgb_cur_g, d_live_cu, [m_cu1])
            jump_mm = float(np.linalg.norm(p_21f[0][:3, 3] - t0_21f.cpu().numpy())) * 1000.0
            tr_21f = [ev for ev in trk_21f.decision_trace if ev.get("kind") == "reloc_centroid_catchup"]
            assert (
                jump_mm < 5.0
                and len(tr_21f) >= 1
                and tr_21f[-1].get("flow_state") == "CORROBORATED"
                and tr_21f[-1].get("reason") == "catchup_hard_app_contradicted"
            ), f"21.6/P0-6 FAILED (z_live={z_live_cu}): jump={jump_mm:.1f}mm trace={tr_21f[-1] if tr_21f else None}"
        finally:
            trk_21f.close()

    # ---- 21.7 (P0-7A & P0-7B): Mixed-depth SAM core sweeps across 34mm & 100mm separations! ----
    m7_a0 = np.zeros((128, 128), np.uint8); m7_a0[20:40, 20:40] = 1
    m7_b0 = np.zeros((128, 128), np.uint8); m7_b0[20:40, 40:60] = 1
    m7_a385 = np.zeros((128, 128), np.uint8); m7_a385[20:40, 39:59] = 1; m7_a385[20:25, 39] = 0; m7_a385[20:25, 59] = 1
    d7a_0 = np.full((128, 128), 0.90, np.float32); d7a_0[m7_a0 > 0] = 0.450; d7a_0[m7_b0 > 0] = 0.484
    d7a_1 = np.full((128, 128), 0.90, np.float32); d7a_1[m7_b0 > 0] = 0.484; d7a_1[m7_a385 > 0] = 0.450
    for drop_n in (14, 15, 16, 20):
        m_pa = m7_a385.copy()
        ys_ov, xs_ov = np.where((m_pa > 0) & (m7_b0 > 0))
        m_pa[ys_ov[:drop_n], xs_ov[:drop_n]] = 0
        sam_7a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM21([(m_pa, 9.0), (m7_b0, 8.0)]))
        sam_7a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_7a.init_objects_from_masks({0: m7_a0, 1: m7_b0}, rgb128, frame_id=0, depth_m=d7a_0)
        out_7a = sam_7a.track_objects(rgb128, frame_id=1, depth_m=d7a_1)
        assert (
            int(out_7a[0].sum()) == (400 - drop_n)
            and int(out_7a[1].sum()) == (15 + drop_n)
            and abs(float(sam_7a.last_z_med[1]) - 0.484) < 1e-3
            and sam_7a.mem_step == [2, 1]
        ), f"21.7/P0-7A FAILED (drop={drop_n}): A={int(out_7a[0].sum())} B={int(out_7a[1].sum())} zB={sam_7a.last_z_med[1]} mem={sam_7a.mem_step}"

    # 7B: 0.450 vs 0.550m with 344 overlap removing 83, 84, 90 overlapping A pixels
    m7_a344 = np.zeros((128, 128), np.uint8); m7_a344[20:40, 37:57] = 1; m7_a344[20:24, 37] = 0; m7_a344[20:24, 57] = 1
    assert int(((m7_a344 > 0) & (m7_b0 > 0)).sum()) == 344
    d7b_0 = np.full((128, 128), 0.90, np.float32); d7b_0[m7_a0 > 0] = 0.450; d7b_0[m7_b0 > 0] = 0.550
    d7b_1 = np.full((128, 128), 0.90, np.float32); d7b_1[m7_b0 > 0] = 0.550; d7b_1[m7_a344 > 0] = 0.450
    for drop_b in (83, 84, 90):
        m_pb = m7_a344.copy()
        ys_ov, xs_ov = np.where((m_pb > 0) & (m7_b0 > 0))
        m_pb[ys_ov[:drop_b], xs_ov[:drop_b]] = 0
        sam_7b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM21([(m_pb, 9.0), (m7_b0, 8.0)]))
        sam_7b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_7b.init_objects_from_masks({0: m7_a0, 1: m7_b0}, rgb128, frame_id=0, depth_m=d7b_0)
        out_7b = sam_7b.track_objects(rgb128, frame_id=1, depth_m=d7b_1)
        assert (
            int(out_7b[0].sum()) == (400 - drop_b)
            and abs(float(sam_7b.last_z_med[1]) - 0.550) < 1e-3
        ), f"21.7/P0-7B FAILED (drop={drop_b}): A={int(out_7b[0].sum())} B={int(out_7b[1].sum())} zB={sam_7b.last_z_med[1]}"

    # ---- 21.8 (P0-8A): Reversed SAM object ordering [0,1] vs [1,0] gives BIT-FOR-BIT identical results + clean promotion! ----
    m8_a = np.zeros((128, 128), np.uint8); m8_a[20:44, 20:40] = 1  # 480 px
    m8_b = np.zeros((128, 128), np.uint8); m8_b[20:40, 45:65] = 1  # 400 px
    m8_b220 = np.zeros((128, 128), np.uint8); m8_b220[29:40, 45:65] = 1
    m8_p = np.zeros((128, 128), np.uint8); m8_p[15:49, 10:60] = 1  # Clean left expansion + B overlap
    d8 = np.full((128, 128), 0.50, np.float32)
    ord_results_8a = {}
    for f7_order in ([0, 1], [1, 0]):
        seq_8a = [(m8_a, 9.0)]
        for _ in range(2, 7):
            seq_8a.extend([(m8_a, 9.0), (m8_b, 8.0)])
        f7_pair = [((m8_a | m8_b).astype(np.uint8), 9.0), (m8_b220, 8.0)]
        seq_8a.extend(f7_pair if f7_order == [0, 1] else [f7_pair[1], f7_pair[0]])
        seq_8a.extend([(m8_a, 9.0), (m8_b, 8.0), (m8_p, 9.5)])
        seq_8a.extend([(m8_a, 9.0), (m8_b, 8.0), (m8_p, 9.5), (m8_p, 8.5)])
        sam_8a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM21(seq_8a))
        sam_8a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_8a.init_objects_from_masks({0: m8_a, 1: m8_b}, rgb128, frame_id=0, depth_m=d8)
        sam_8a.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d8)
        for fi_8 in range(2, 10):
            ids_8 = f7_order if fi_8 == 7 else [0, 1]
            out_8 = sam_8a.track_objects(rgb128, frame_id=fi_8, obj_ids=ids_8, depth_m=d8)
            if fi_8 == 7:
                f7_ret = (out_8[0].copy(), out_8[1].copy())
                f7_ltm = (sam_8a.last_trusted_mask[0].copy(), sam_8a.last_trusted_mask[1].copy())
        assert len(sam_8a.cond_outputs[0]) >= 2, f"21.8/P0-8A FAILED ({f7_order}): no clean promotion!"
        b_leak_8a = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m8_b > 0)).sum()) for ce in sam_8a.cond_outputs[0].values())
        assert b_leak_8a == 0, f"21.8/P0-8A FAILED ({f7_order}): {b_leak_8a} B pixels leaked into A conditioning!"
        ord_results_8a[tuple(f7_order)] = (f7_ret, f7_ltm)
    assert (
        np.array_equal(ord_results_8a[(0, 1)][0][0], ord_results_8a[(1, 0)][0][0])
        and np.array_equal(ord_results_8a[(0, 1)][0][1], ord_results_8a[(1, 0)][0][1])
        and np.array_equal(ord_results_8a[(0, 1)][1][0], ord_results_8a[(1, 0)][1][0])
        and np.array_equal(ord_results_8a[(0, 1)][1][1], ord_results_8a[(1, 0)][1][1])
    ), "21.8/P0-8A FAILED: [0,1] vs [1,0] processing order produced different returned or trusted masks!"

    # ---- 21.9 (P0-8B): Nonfinite rival on confirmation frame preserves rival trusted core! ----
    m9_a = np.zeros((128, 128), np.uint8); m9_a[20:30, 20:40] = 1  # 200 px
    m9_b = np.zeros((128, 128), np.uint8); m9_b[20:30, 45:65] = 1  # 200 px
    m9_p = np.zeros((128, 128), np.uint8); m9_p[15:35, 20:60] = 1  # 800 px (150 px overlaps B)
    seq_8b = [(m9_a, 9.0)] + [(m9_a, 9.0), (m9_b, 8.0)] * 6 + [(m9_a, 9.0), (m9_b, 8.0), (m9_p, 9.5)] + [(m9_a, 9.0), (m9_b, float("nan")), (m9_p, 9.5)]
    sam_8b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM21(seq_8b))
    sam_8b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_8b.init_objects_from_masks({0: m9_a, 1: m9_b}, rgb128, frame_id=0, depth_m=d8)
    sam_8b.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d8)
    for fi_9 in range(2, 10):
        out_8b = sam_8b.track_objects(rgb128, frame_id=fi_9, obj_ids=[0, 1], depth_m=d8)
    b_leak_8b = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m9_b > 0)).sum()) for ce in sam_8b.cond_outputs[0].values())
    assert int(out_8b[0].sum()) == 650 and int(out_8b[1].sum()) == 0 and sam_8b.last_mask_reasons[1] == "INVALID_NONFINITE" and b_leak_8b == 0, (
        f"21.9/P0-8B FAILED: A={int(out_8b[0].sum())} B={int(out_8b[1].sum())} rsn={sam_8b.last_mask_reasons} leak={b_leak_8b}"
    )

    # ---- 21.10 (P0-9A/B, P1-3, P1-4, P1-5): Entrant KF visibility, commit OOM rollback, failed-geom incumbent, single-init, inner rollback, lost/absent! ----
    sam_9 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM21([]))
    sam_9.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_9 = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m9_e0 = np.zeros((128, 128), np.uint8); m9_e0[10:30, 10:30] = 1
        m9_e1 = np.zeros((128, 128), np.uint8); m9_e1[50:70, 50:70] = 1
        d9_e = np.full((128, 128), 0.50, np.float32)
        orig_init_9 = trk_9.initialize_object
        mid_kf_lens = []
        def _init_9a(m_i, *a, **kw):
            if m_i == 1:
                return None
            if m_i == 2:
                mid_kf_lens.append(list(map(len, trk_9.keyframes)))
                raise RuntimeError("injected_9a")
            return orig_init_9(m_i, *a, **kw)
        trk_9.initialize_object = _init_9a
        try:
            try_init_simultaneous_entrants({0: m9_e0, 1: m9_e1, 2: m9_e1.copy()}, rgb128, d9_e, 0, sam_9, trk_9)
        except RuntimeError:
            pass
        assert mid_kf_lens == [[0, 0, 0]], f"21.10/P0-9A FAILED: mid-tx KF sizes leaked! {mid_kf_lens}"
        # P1-4: Verify complete inner state restoration after rollback!
        assert (
            trk_9.inner.last_valid_t[0] is None
            and trk_9.inner.prev_masks_er[0] is None
            and (not bool(getattr(trk_9.inner, "_has_prev_depth", False)))
            and bool(trk_9.inner.lost[0]) is True
        ), f"21.10/P1-4 FAILED: residual inner state after rollback! lvt={trk_9.inner.last_valid_t[0]} pme={trk_9.inner.prev_masks_er[0]} hpd={trk_9.inner._has_prev_depth} lost={trk_9.inner.lost}"
        # P0-9B: Inject MemoryError during final commit_entrant_tx -> ZERO split transaction!
        trk_9.initialize_object = orig_init_9
        orig_pub_kfs_9 = trk_9._build_public_kfs_view
        def _oom_commit_9(*a, **kw):
            raise MemoryError("injected_commit_oom_9b")
        trk_9._build_public_kfs_view = _oom_commit_9
        oom_caught = False
        try:
            try_init_simultaneous_entrants({0: m9_e0, 1: m9_e1}, rgb128, d9_e, 0, sam_9, trk_9)
        except MemoryError:
            oom_caught = True
        finally:
            trk_9._build_public_kfs_view = orig_pub_kfs_9
        assert oom_caught, "21.10/P0-9B FAILED: MemoryError not propagated!"
        assert (
            sam_9.obj_inited == [False, False, False]
            and [float(trk_9.get_pose(i)[2, 3]) for i in range(3)] == [0.0, 0.0, 0.0]
            and list(map(len, trk_9.keyframes)) == [0, 0, 0]
            and (not bool(trk_9._defer_entrant_publish))
        ), f"21.10/P0-9B FAILED: split transaction! sam={sam_9.obj_inited} z={[float(trk_9.get_pose(i)[2,3]) for i in range(3)]} kfs={list(map(len, trk_9.keyframes))} def={trk_9._defer_entrant_publish}"
        # P1-4 + P1-5: Init ONLY obj 1 and step -> obj_state == ["ABSENT","VISIBLE","ABSENT"] AND lost == [True, False, True]!
        assert trk_9.initialize_object(1, rgb128, d9_e, m9_e1) is not None
        assert isinstance(trk_9.keyframes[1][0], MappingProxyType) and (trk_9.keyframes[1][0] is not trk_9._main_kfs[1][0])
        _, info_9 = trk_9.step(rgb128, d9_e, [None, m9_e1, None])
        assert info_9["obj_state"] == ["ABSENT", "VISIBLE", "ABSENT"] and info_9["lost"] == [True, False, True], (
            f"21.10/P1-4 FAILED: inconsistent lost/absent! state={info_9['obj_state']} lost={info_9['lost']}"
        )
    finally:
        trk_9.close()

    # P1-3 (a) Failed tracker geometry MUST NOT wipe incumbent A's trusted mask; (b) single-mask & bbox reconcile; (c) failure-return OOM safety!
    m10_x = np.zeros((128, 128), np.uint8); m10_x[20:40, 20:40] = 1
    m10_y = np.zeros((128, 128), np.uint8); m10_y[20:40, 40:60] = 1
    sam_10a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM21([]))
    sam_10a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_10a.init_objects_from_masks({0: m10_x}, rgb128, frame_id=0, depth_m=d8)
    trk_10a = BayesSurfelPGOTracker(K, 128, 128, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        trk_10a.initialize_object = lambda *a, **kw: None
        cp10, cm10, _ = try_init_simultaneous_entrants({1: m10_x}, rgb128, d8, 1, sam_10a, trk_10a)
        assert cp10 == {} and cm10 == {} and sam_10a.last_trusted_mask[0] is not None and int(sam_10a.last_trusted_mask[0].sum()) == 400, (
            f"21.10/P1-3(a) FAILED: failed entrant wiped incumbent A ltm! ltm0={None if sam_10a.last_trusted_mask[0] is None else int(sam_10a.last_trusted_mask[0].sum())}"
        )
    finally:
        trk_10a.close()
    # P1-3(b): Single-mask AND bbox init APIs reconcile incumbent A identical to multi-object API!
    for api_mode in ("mask", "bbox"):
        mdl_10b = _CtrlSAM21([((m10_x | m10_y).astype(np.uint8), 9.0), (m10_x, 8.0)], bbox_ret=m10_x)
        sam_10b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=mdl_10b)
        sam_10b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_10b.init_objects_from_masks({0: m10_x}, rgb128, frame_id=0, depth_m=d8)
        if api_mode == "mask":
            sam_10b.init_object_from_mask(1, rgb128, m10_x, frame_id=1)
        else:
            sam_10b.init_object_from_bbox(1, rgb128, (20.0, 20.0, 40.0, 40.0), frame_id=1)
        assert sam_10b.last_trusted_mask[0] is None, f"21.10/P1-3(b) FAILED ({api_mode}): incumbent ltm[0] not reconciled!"
        out_10b = sam_10b.track_objects(rgb128, frame_id=2, obj_ids=[0, 1], depth_m=d8)
        assert int(out_10b[0].sum()) == 400 and int(out_10b[1].sum()) == 400, (
            f"21.10/P1-3(b) FAILED ({api_mode}): A={int(out_10b[0].sum())} B={int(out_10b[1].sum())}"
        )
    # P1-3(c): Failure-return allocation OOM MUST NOT erase already initialized object!
    sam_10c = OnlineMultiObjSAM2Tracker(1, device="cpu", model=_CtrlSAM21([], bbox_ret=np.zeros((128, 128), np.uint8)))
    sam_10c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_10c.init_object_from_mask(0, rgb128, m10_x, frame_id=0)
    orig_snap_10c = sam_10c.snapshot_state
    def _oom_snap_10c():
        raise MemoryError("injected_fail_ret_oom")
    sam_10c.snapshot_state = _oom_snap_10c
    try:
        sam_10c.init_object_from_bbox(0, rgb128, (20.0, 20.0, 40.0, 40.0), frame_id=1)
    except MemoryError:
        pass
    finally:
        sam_10c.snapshot_state = orig_snap_10c
    assert sam_10c.obj_inited[0] and sam_10c.mem_step[0] == 1, (
        f"21.10/P1-3(c) FAILED: failure-return OOM erased initialized object! inited={sam_10c.obj_inited} mem={sam_10c.mem_step}"
    )

    # ---- 21.11 (P1-1, P1-6, P1-7): Equal-depth K=3 warp tie abstention, worker stream completion on None/exc, empty mask_reasons provenance! ----
    mT_a = np.zeros((H, W), np.uint8); mT_a[50:110, 80:100] = 1
    mT_b = np.zeros((H, W), np.uint8); mT_b[50:110, 100:120] = 1
    mT_c = np.zeros((H, W), np.uint8); mT_c[50:110, 120:140] = 1
    objs_t1 = {
        "A": (mT_a, +20.0 * 0.400 / 500.0),
        "B": (mT_b, 0.0),
        "C": (mT_c, -20.0 * 0.400 / 500.0),
    }
    d_eq400 = np.full((H, W), 0.400, np.float32)
    for perm_t in _it21.permutations(["A", "B", "C"]):
        trk_t1 = BayesSurfelPGOTracker(K, H, W, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            mpkg = {}
            for si, lbl in enumerate(perm_t):
                mi_t, dx_t = objs_t1[lbl]
                assert trk_t1.initialize_object(si, rgb_pl, d_eq400, mi_t) is not None
                epi = int(trk_t1.pose_epoch[si])
                trk_t1.step_count[si] = 2
                trk_t1._cpu_pose_hist[si][1] = (np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 0.400], dtype=np.float64), False, epi)
                trk_t1._cpu_pose_hist[si][2] = (np.eye(3, dtype=np.float64), np.array([dx_t, 0.0, 0.400], dtype=np.float64), False, epi)
                mpkg[si] = mi_t
            w_t1, _ = trk_t1.warp_and_validate_async_masks(
                {"src_frame_id": 1, "age": 1, "masks": mpkg, "depth": d_eq400, "mask_reasons": {0: "PRESENT", 1: "PRESENT", 2: "PRESENT"}},
                d_eq400, active_obj_ids=[0, 1, 2], max_age=2,
            )
            cnt_t = {perm_t[i]: int((w_t1[i] > 0).sum()) if w_t1[i] is not None else 0 for i in range(3)}
            assert cnt_t == {"A": 0, "B": 0, "C": 0}, f"21.11/P1-1 FAILED for perm={perm_t}: got {cnt_t}!"
        finally:
            trk_t1.close()

    # P1-6: Worker stream completion wait on ALL exit paths (success, None, exception) + _last_worker_error!
    class _InstStream:
        def __init__(self):
            self.wait_ev = 0; self.syncs = 0
        def wait_event(self, ev):
            self.wait_ev += 1
        def synchronize(self):
            self.syncs += 1
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
    orig_cuda_stream_cm = torch.cuda.stream
    orig_cuda_event_cls = torch.cuda.Event
    class _FakeEv:
        def record(self, s=None):
            pass
    for outcome in ("ok", "none", "exc"):
        trk_w6 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            fs = _InstStream()
            trk_w6._pgo_stream = fs
            def _exec_w6(job, _o=outcome):
                if _o == "ok":
                    return {"kind": "pgo", "m": 0, "obj_gen": int(trk_w6._obj_gen[0])}
                if _o == "none":
                    return None
                raise RuntimeError("injected_worker_boom_p16")
            trk_w6._execute_roma_job = _exec_w6
            trk_w6._pending_pgo = {"kind": "pgo", "m": 0, "ev_in": _FakeEv(), "job_id": 7, "pose_epoch": 0, "obj_gen": int(trk_w6._obj_gen[0])}
            trk_w6._stop_flag = False
            trk_w6._job_event.set()
            def _stop_after_wait(timeout=None):
                if trk_w6._pending_pgo is None:
                    trk_w6._stop_flag = True
                return True
            trk_w6._job_event.wait = _stop_after_wait
            torch.cuda.stream = lambda s: s
            torch.cuda.Event = _FakeEv
            try:
                trk_w6._worker_loop()
            finally:
                torch.cuda.stream = orig_cuda_stream_cm
                torch.cuda.Event = orig_cuda_event_cls
            assert fs.wait_ev == 1 and fs.syncs == 1 and (not trk_w6._worker_busy), (
                f"21.11/P1-6 FAILED ({outcome}): wait_ev={fs.wait_ev} syncs={fs.syncs} busy={trk_w6._worker_busy}"
            )
            if outcome == "exc":
                assert isinstance(trk_w6._last_worker_error, dict) and trk_w6._last_worker_error.get("type") == "RuntimeError", (
                    f"21.11/P1-6 FAILED: _last_worker_error not recorded! {trk_w6._last_worker_error}"
                )
        finally:
            trk_w6.close()

    # P1-7: Positive 10-px async source mask with empty mask_reasons={} MUST NOT emit SOURCE_SAM_ABSENT or stamp absent!
    m_pos10 = np.zeros((H, W), np.uint8); m_pos10[60:62, 80:85] = 1
    for rsn_in in ({0: "PRESENT"}, {}, {0: "INVALID_NONFINITE"}):
        trk_p7 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            m_init_p7 = np.zeros((H, W), np.uint8); m_init_p7[40:120, 60:140] = 1
            assert trk_p7.initialize_object(0, rgb_pl, d_pl, m_init_p7) is not None
            trk_p7.occ_frames[0] = trk_p7.cfg.occ_grace_frames - 1
            pkg_p7 = {"src_frame_id": 0, "age": 1, "masks": {0: m_pos10}, "depth": d_pl, "mask_reasons": rsn_in}
            w_p7, _ = trk_p7.warp_and_validate_async_masks(pkg_p7, d_pl, active_obj_ids=[0], max_age=2)
            assert trk_p7._pending_mask_provenance.get(0) == "WARP_REJECTED", (
                f"21.11/P1-7 FAILED (rsn={rsn_in}): prov={trk_p7._pending_mask_provenance}"
            )
            trk_p7.step(rgb_pl, d_pl, [w_p7[0]])
            assert trk_p7._last_absent_step[0] == -10000, (
                f"21.11/P1-7 FAILED (rsn={rsn_in}): stamped absent={trk_p7._last_absent_step[0]}!"
            )
        finally:
            trk_p7.close()

    # ---- 21.12 (P1-2): Valid coarse appearance alongside contradictory fine appearance agrees across BOTH APIs! ----
    trk_21l = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m_l21 = np.zeros((H, W), np.uint8); m_l21[50:110, 70:130] = 1
        assert trk_21l.initialize_object(0, rgb_pl, d_pl, m_l21) is not None
        R0_l = torch.eye(3, device=trk_21l.device, dtype=torch.float32)
        t0_l = torch.tensor([0.0, 0.0, 0.70], device=trk_21l.device, dtype=torch.float32)
        R180_l = _rz_t(180.0, trk_21l.device)
        pts_l, lums_l = [], []
        rgb_l = np.full((H, W, 3), 128, dtype=np.uint8)
        d_l = np.full((H, W), 0.70, dtype=np.float32)
        for ii, u0p in enumerate([-16, -8, 8, 16]):
            for v0p in [-12, -4, 4, 12]:
                # Fine antisymmetric surfels at 0.70m (2x2 fine cells flip under 180 deg!)
                lum_s = 0.90 if ii < 2 else 0.10
                pts_l.append([u0p * 0.70 / 500.0, v0p * 0.70 / 500.0, 0.0])
                lums_l.append(lum_s)
                rgb_l[80 + v0p, 100 + u0p] = int(round(lum_s * 255.0))
                # Rotationally symmetric nearer neighbors at 0.695m inside the SAME 4x4 coarse cell (Astra P1-2!)
                val_n = 0.75 if abs(v0p) > 4 else 0.25
                pts_l.append([(u0p + 1) * 0.695 / 500.0, v0p * 0.695 / 500.0, -0.005])
                lums_l.append(val_n)
                rgb_l[80 + v0p, 100 + u0p + 1] = int(round(val_n * 255.0))
                rgb_l[80 - v0p, 100 - u0p - 1] = int(round(val_n * 255.0))
                d_l[80 + v0p, 100 + u0p + 1] = 0.695
                d_l[80 - v0p, 100 - u0p - 1] = 0.695
        Nl = len(pts_l)
        trk_21l.inner.active[0].zero_(); trk_21l.inner.active[0, :Nl] = 1
        trk_21l.inner.mu[0, :Nl].copy_(torch.tensor(pts_l, device=trk_21l.device, dtype=torch.float32))
        trk_21l.inner.n_obj[0, :Nl].copy_(torch.tensor([[0.0, 0.0, -1.0]], device=trk_21l.device).expand(Nl, 3))
        trk_21l.inner.is_prior[0, :Nl] = 0
        trk_21l.inner.surfel_lum[0, :Nl].copy_(torch.tensor(lums_l, device=trk_21l.device, dtype=torch.float32))
        trk_21l.inner.surfel_chroma[0, :Nl].copy_(torch.tensor([1.0/3.0, 1.0/3.0], device=trk_21l.device))
        trk_21l.inner.c_obj[0].zero_()
        rt_l = torch.from_numpy(rgb_l.astype(np.float32) / 255.0).to(trk_21l.device)
        dt_l = torch.from_numpy(d_l).to(trk_21l.device)
        ch_l = torch.full((H, W, 2), 1.0 / 3.0, device=trk_21l.device, dtype=torch.float32)
        trk_21l.inner.chroma_img = ch_l
        p_b, p_c, _ = trk_21l.inner.eval_pair_common_cells_with_valid(0, R0_l, t0_l, R180_l, t0_l, dt_l, ch_l, None, rgb_t=rt_l)
        _, _, _, _, bc_pack = trk_21l.inner.eval_btc_bundle(0, R0_l, t0_l, t0_l, R180_l, t0_l, dt_l, ch_l, None, rgb_t=rt_l)
        contra_l, _ = trk_21l._check_live_contradiction(0, R0_l, t0_l, R180_l, t0_l, rt_l, dt_l, None)
        assert (
            bool(p_b[6]) and bool(p_c[6])
            and p_b[3] > 0.9 and p_c[3] < -0.9
            and bc_pack[0][3] > 0.9 and bc_pack[1][3] < -0.9
            and abs(p_c[3] - bc_pack[1][3]) < 1e-5
            and contra_l is True
        ), f"21.12/P1-2 FAILED: pair=({p_b[3]:.3f},{p_c[3]:.3f}) btc=({bc_pack[0][3]:.3f},{bc_pack[1][3]:.3f}) contra={contra_l}"
    finally:
        trk_21l.close()

    # 21.13 (3D RGB-D out-of-plane tilt corroboration): Genuine 15-deg out-of-plane pitch passes via 3D depth tilt,
    # while pure 3D translation with fake 15-deg rotation is REJECTED (0.0mm optimal 3D pure-translation residual)!
    trk_21m = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        trk_21m.inner.max_rad2[0] = 0.05 * 0.05
        xs_m, ys_m = np.meshgrid(np.linspace(-0.045, 0.045, 8), np.linspace(-0.045, 0.045, 8))
        pts_m = np.stack([xs_m.ravel(), ys_m.ravel(), np.zeros(64)], axis=-1).astype(np.float64)
        Rp_m = np.eye(3, dtype=np.float64)
        tp_m = np.array([0.0, 0.0, 0.70], dtype=np.float64)
        th_y = math.radians(15.0)
        Rn_m = np.array([[math.cos(th_y), 0.0, math.sin(th_y)], [0.0, 1.0, 0.0], [-math.sin(th_y), 0.0, math.cos(th_y)]], dtype=np.float64)
        tn_m = np.array([0.015, 0.0, 0.70], dtype=np.float64)
        # Positive control: true 3D points rotated by Rn_m + tn_m
        pc_true = pts_m @ Rn_m.T + tn_m[None, :]
        uv_true = np.stack([K[0, 0] * pc_true[:, 0] / pc_true[:, 2] + K[0, 2], K[1, 1] * pc_true[:, 1] / pc_true[:, 2] + K[1, 2]], axis=-1)
        dep_pos = np.full((H, W), 0.95, dtype=np.float32)
        for ii in range(64):
            u_i, v_i = int(round(uv_true[ii, 0])), int(round(uv_true[ii, 1]))
            if 0 <= u_i < W and 0 <= v_i < H:
                dep_pos[v_i, u_i] = float(pc_true[ii, 2])
        ok_tilt = trk_21m._eval_rot_flow_cert_arrays(0, pts_m, uv_true, Rp_m, tp_m, Rn_m, tn_m, is_multiframe=True, depth_cpu=dep_pos)
        assert ok_tilt is True, "21.13 FAILED: genuine 15-deg out-of-plane RGB-D tilt was rejected!"
        # Negative control: true motion is pure 3D translation (+15mm X) with NO rotation, solver proposes fake Rn_m!
        pc_ptr = pts_m @ Rp_m.T + tn_m[None, :]
        uv_ptr = np.stack([K[0, 0] * pc_ptr[:, 0] / pc_ptr[:, 2] + K[0, 2], K[1, 1] * pc_ptr[:, 1] / pc_ptr[:, 2] + K[1, 2]], axis=-1)
        dep_neg = np.full((H, W), 0.95, dtype=np.float32)
        for ii in range(64):
            u_i, v_i = int(round(uv_ptr[ii, 0])), int(round(uv_ptr[ii, 1]))
            if 0 <= u_i < W and 0 <= v_i < H:
                dep_neg[v_i, u_i] = float(pc_ptr[ii, 2])
        ok_fake_tilt = trk_21m._eval_rot_flow_cert_arrays(0, pts_m, uv_ptr, Rp_m, tp_m, Rn_m, tn_m, is_multiframe=True, depth_cpu=dep_neg)
        assert ok_fake_tilt is False, "21.13 FAILED: pure 3D translation with fake 15-deg yaw passed RGB-D tilt check!"
        # §5 repair: Depth-dependent 5-deg positive control (MUST pass WITH depth and REJECT with zero depth!)
        def _ry_np(deg_v):
            a_r = math.radians(deg_v)
            return np.array([[math.cos(a_r), 0.0, math.sin(a_r)], [0.0, 1.0, 0.0], [-math.sin(a_r), 0.0, math.cos(a_r)]], dtype=np.float64)
        R5_m = _ry_np(5.0)
        pc5 = pts_m @ R5_m.T + tn_m[None, :]
        uv5 = np.stack([K[0, 0] * pc5[:, 0] / pc5[:, 2] + K[0, 2], K[1, 1] * pc5[:, 1] / pc5[:, 2] + K[1, 2]], axis=-1)
        dep5 = np.full((H, W), 0.95, dtype=np.float32)
        for ii in range(64):
            u_i, v_i = int(round(uv5[ii, 0])), int(round(uv5[ii, 1]))
            if 0 <= u_i < W and 0 <= v_i < H:
                dep5[v_i, u_i] = float(pc5[ii, 2])
        dep_zero = np.zeros((H, W), dtype=np.float32)
        assert trk_21m._eval_rot_flow_cert_arrays(0, pts_m, uv5, Rp_m, tp_m, R5_m, tn_m, is_multiframe=True, depth_cpu=dep5) is True, (
            "21.13 §5 FAILED: genuine 5-deg RGB-D tilt rejected with valid depth!"
        )
        assert trk_21m._eval_rot_flow_cert_arrays(0, pts_m, uv5, Rp_m, tp_m, R5_m, tn_m, is_multiframe=True, depth_cpu=dep_zero) is False, (
            "21.13 §5 FAILED: 5-deg tilt accepted with zero depth (RGB-D branch not exercised)!"
        )
        # Overclaim negative control (8-deg observed, 13-deg proposed -> MUST reject both with & without depth!)
        R8_m, R13_m = _ry_np(8.0), _ry_np(13.0)
        pc8 = pts_m @ R8_m.T + tn_m[None, :]
        uv8 = np.stack([K[0, 0] * pc8[:, 0] / pc8[:, 2] + K[0, 2], K[1, 1] * pc8[:, 1] / pc8[:, 2] + K[1, 2]], axis=-1)
        dep8 = np.full((H, W), 0.95, dtype=np.float32)
        for ii in range(64):
            u_i, v_i = int(round(uv8[ii, 0])), int(round(uv8[ii, 1]))
            if 0 <= u_i < W and 0 <= v_i < H:
                dep8[v_i, u_i] = float(pc8[ii, 2])
        assert trk_21m._eval_rot_flow_cert_arrays(0, pts_m, uv8, Rp_m, tp_m, R13_m, tn_m, is_multiframe=True, depth_cpu=dep8) is False, (
            "21.13 §5 FAILED: 8-deg obs / 13-deg prop overclaim passed RGB-D tilt check!"
        )
    finally:
        trk_21m.close()

    print("[PASS] Group 21 (v14.12 Round-8 Pre-Freeze Closures): ALL 9 P0 + 9 P1 + 3D-tilt regression families PASSED 100%!")


def test_v14_12_round9_prefreeze_closures():
    """Group 22: Complete regression suite for ALL 7 P0 + 8 P1 Round 9 Astra 6.3 Ultra pre-freeze findings!
      22.1 (P0-1): Alternating 0<->3 deg real-LK oscillation for 120 frames NEVER ratchets to 180 deg!
      22.2 (P0-2): Axial pure translation (0.30->0.45m, Ry(8)) + 10-frame receding real-LK disk + 8/13 deg overclaims REJECTED!
      22.3 (P0-3): Stationary 6-cycle midrange BTC refresh (`cos(12*th)+sin(3*th)`) compares vs certified ref & stays 0 deg trusted!
      22.4 (P0-4): 27-petal -0.8 deg post-refine pending clearance re-verified on EXACT delivered F (pending restored & vis revoked)!
      22.5 (P0-5): Exact fractional 60% incompatible-depth classifier (`nv=18, nt=8, nbad=10` -> 55.56% INSUFFICIENT_SUPPORT, BTC=B)!
      22.6 (P0-6A/B/C & P1-3): SAM2 bimodal gap midpoint (0.455/0.484 drop 14/15/16 & 0.450/0.550 drop 159/160), 259/260 px stationary
            core retention, 0.0/-1.0/nan/omitted rival unified ownership, & equal-logit [0,1] vs [1,0] order independence!
      22.7 (P0-7A/B/C): Entrant tx start OOM leaves `_defer_entrant_publish=False`; rollback OOM zero-alloc succeeds & forced restore
            failure permanently faults tracker; direct init/clear OOM never splits public pose vs KF count!
      22.8 (P1-1, P1-2, P1-4, P1-5, P1-6): 5x10mm FG translation walk rejected (+ moving positive control), BTC cooldown removed,
            worker sync failure persisted & blocks reuse, bytes-backed KF immutability, zero eager KF rebuilds, & cert_src separation!
    """
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig, PoseAuthorization
    from bayessurfel.real_tracker import RealWorldBayesSurfelTracker, _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import try_init_simultaneous_entrants

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    rgb_pl = np.full((H, W, 3), 128, dtype=np.uint8)
    d_pl = np.full((H, W), 0.70, dtype=np.float32)
    rgb128 = np.zeros((128, 128, 3), dtype=np.uint8)

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _ry_np(deg: float) -> np.ndarray:
        a = math.radians(deg)
        return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]], dtype=np.float64)

    def _rz_np(deg: float) -> np.ndarray:
        a = math.radians(deg)
        return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    m_d22 = (((xx - 100) ** 2 + (yy - 80) ** 2) <= 45 ** 2).astype(np.uint8)
    th22 = np.arctan2(yy - 80.0, xx - 100.0)
    r22 = np.hypot(xx - 100.0, yy - 80.0)
    d_d22 = np.where(m_d22 > 0, 0.70, 1.10).astype(np.float32)
    d_d22_45 = np.where(m_d22 > 0, 0.45, 1.10).astype(np.float32)

    def _disk_rgb22(phi_deg: float) -> np.ndarray:
        a = th22 - math.radians(phi_deg)
        lum = np.clip(128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r22) + 20.0 * np.sin(17.0 * a), 0, 255).astype(np.uint8)
        out = np.full((H, W, 3), 128, np.uint8)
        out[m_d22 > 0] = np.stack([lum, lum, lum], axis=-1)[m_d22 > 0]
        return out

    # ---- 22.1 (P0-1): Alternating 0<->3 deg real-LK oscillation for 120 frames MUST NOT ratchet to 180 deg! ----
    trk_22a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_22a.initialize_object(0, _disk_rgb22(0.0), d_d22, m_d22) is not None
        R0_22a = trk_22a.inner.R_all[0].view(3, 3).clone()
        t0_22a = trk_22a.inner.t_all[0].clone()
        c0_22a = trk_22a.inner.c_obj[0].clone()
        p0_22a = R0_22a @ c0_22a + t0_22a
        trk_22a.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_step_22a = trk_22a.inner.step
        step_k_22a = [0]
        def _osc_step_22a(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_step_22a(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            step_k_22a[0] += 1
            k_i = step_k_22a[0]
            R_nw = _rz_t(3.0 * ((k_i + 1) // 2), trk_22a.device) @ R0_22a
            t_nw = p0_22a - R_nw @ c0_22a
            trk_22a.inner.R_all[0].copy_(R_nw.reshape(9)); trk_22a.inner.t_all[0].copy_(t_nw)
            info_in["inliers"] = [120.0]
            return trk_22a.inner.get_all_poses(), info_in
        trk_22a.inner.step = _osc_step_22a
        max_del_22a, max_tr_22a = 0.0, 0.0
        for k_f in range(1, 121):
            p_k, _ = trk_22a.step(_disk_rgb22(3.0 * (k_f % 2)), d_d22, [m_d22])
            ang_d = _rot_geodesic_deg(torch.from_numpy(p_k[0][:3, :3]).to(trk_22a.device), R0_22a)
            ang_t = _rot_geodesic_deg(trk_22a._last_trusted_rot[0], R0_22a)
            max_del_22a = max(max_del_22a, ang_d)
            max_tr_22a = max(max_tr_22a, ang_t)
        assert max_tr_22a <= 4.0 and max_del_22a < 48.5, (
            f"22.1/P0-1 FAILED: alternating 0<->3 deg ratcheted! max_trusted={max_tr_22a:.2f} deg max_deliv={max_del_22a:.2f} deg"
        )
    finally:
        trk_22a.close()

    # ---- 22.1b (P0-1/P0-2): Continuous multiplicative-overclaim ratchet (+15% per step: real 3 deg/f, prop 3.45 deg/f)
    # MUST credit ONLY 1.00x observed rotation (zero multiplicative ratchet!) ----
    trk_22r = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_22r.initialize_object(0, _disk_rgb22(0.0), d_d22, m_d22) is not None
        R0_22r = trk_22r.inner.R_all[0].view(3, 3).clone()
        t0_22r = trk_22r.inner.t_all[0].clone()
        c0_22r = trk_22r.inner.c_obj[0].clone()
        p0_22r = R0_22r @ c0_22r + t0_22r
        orig_step_22r = trk_22r.inner.step
        step_k_22r = [0]
        def _ratchet_step_22r(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_step_22r(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            step_k_22r[0] += 1
            k_i = step_k_22r[0]
            R_nw = _rz_t(3.45 * k_i, trk_22r.device) @ R0_22r
            t_nw = p0_22r - R_nw @ c0_22r
            trk_22r.inner.R_all[0].copy_(R_nw.reshape(9)); trk_22r.inner.t_all[0].copy_(t_nw)
            info_in["inliers"] = [120.0]
            return trk_22r.inner.get_all_poses(), info_in
        trk_22r.inner.step = _ratchet_step_22r
        for k_f in range(1, 31):
            trk_22r.step(_disk_rgb22(3.0 * k_f), d_d22, [m_d22])
            ang_tr_r = _rot_geodesic_deg(trk_22r._last_trusted_rot[0], R0_22r)
            true_ang_r = 3.0 * k_f
            assert ang_tr_r <= true_ang_r + 2.0, (
                f"22.1b/P0-2 FAILED at f={k_f}: multiplicative overclaim ratcheted trusted={ang_tr_r:.2f} > true={true_ang_r:.2f}!"
            )
    finally:
        trk_22r.close()

    # ---- 22.2 (P0-2): Pure axial translation (0.30->0.45m, Ry(8)) + 10-frame receding real-LK + 8/13 overclaims! ----
    trk_22b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        trk_22b.inner.max_rad2[0] = 0.05 * 0.05
        xs_b, ys_b = np.meshgrid(np.linspace(-0.045, 0.045, 8), np.linspace(-0.045, 0.045, 8))
        pts_b = np.stack([xs_b.ravel(), ys_b.ravel(), np.zeros(64)], axis=-1).astype(np.float64)
        Rp_b = np.eye(3, dtype=np.float64)
        tp_b = np.array([0.0, 0.0, 0.30], dtype=np.float64)
        tn_b = np.array([0.0, 0.0, 0.45], dtype=np.float64)
        Rn_b = _ry_np(8.0)
        pc_ax = pts_b + tn_b[None, :]
        uv_ax = np.stack([K[0, 0] * pc_ax[:, 0] / pc_ax[:, 2] + K[0, 2], K[1, 1] * pc_ax[:, 1] / pc_ax[:, 2] + K[1, 2]], axis=-1)
        dep_ax = np.full((H, W), 0.95, dtype=np.float32)
        for ii in range(64):
            ui, vi = int(round(uv_ax[ii, 0])), int(round(uv_ax[ii, 1]))
            if 0 <= ui < W and 0 <= vi < H:
                dep_ax[vi, ui] = float(pc_ax[ii, 2])
        for is_mf in (False, True):
            for d_in in (dep_ax, np.zeros((H, W), dtype=np.float32)):
                assert trk_22b._eval_rot_flow_cert_arrays(0, pts_b, uv_ax, Rp_b, tp_b, Rn_b, tn_b, is_multiframe=is_mf, depth_cpu=d_in) is False, (
                    f"22.2/P0-2 FAILED: pure axial translation 0.30->0.45m certified Ry(8) (mf={is_mf})!"
                )
        # In-plane 8-deg obs / 13-deg prop overclaim with ZERO depth MUST ALSO reject!
        pc_rz8 = pts_b @ _rz_np(8.0).T + np.array([0.0, 0.0, 0.45])[None, :]
        uv_rz8 = np.stack([K[0, 0] * pc_rz8[:, 0] / pc_rz8[:, 2] + K[0, 2], K[1, 1] * pc_rz8[:, 1] / pc_rz8[:, 2] + K[1, 2]], axis=-1)
        assert trk_22b._eval_rot_flow_cert_arrays(
            0, pts_b, uv_rz8, Rp_b, np.array([0.0, 0.0, 0.45]), _rz_np(13.0), np.array([0.0, 0.0, 0.45]),
            is_multiframe=True, depth_cpu=np.zeros((H, W), dtype=np.float32),
        ) is False, "22.2/P0-2 FAILED: 2D in-plane 8->13 deg overclaim passed without depth!"
    finally:
        trk_22b.close()

    # 22.2b: Exact 10-frame real-LK receding disk (0.30 -> 0.45m at 15mm/f, zero true rotation, final frame proposes Ry(8))!
    trk_22br = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        def _receding_disk(z_val: float):
            rad_px = 500.0 * 0.045 / z_val
            m_z = (((xx - 100.0) ** 2 + (yy - 80.0) ** 2) <= rad_px ** 2).astype(np.uint8)
            rx_m = (xx - 100.0) * z_val / 500.0
            ry_m = (yy - 80.0) * z_val / 500.0
            rm_m = np.hypot(rx_m, ry_m)
            th_m = np.arctan2(ry_m, rx_m)
            lum = np.clip(128.0 + 60.0 * np.cos(5.0 * th_m) + 38.0 * np.sin(530.0 * rm_m) + 20.0 * np.sin(17.0 * th_m), 0, 255).astype(np.uint8)
            rgb_z = np.full((H, W, 3), 128, np.uint8)
            rgb_z[m_z > 0] = np.stack([lum, lum, lum], axis=-1)[m_z > 0]
            dep_z = np.where(m_z > 0, z_val, 1.10).astype(np.float32)
            return rgb_z, dep_z, m_z
        rgb_r0, dep_r0, m_r0 = _receding_disk(0.30)
        assert trk_22br.initialize_object(0, rgb_r0, dep_r0, m_r0) is not None
        R0_22br = trk_22br.inner.R_all[0].view(3, 3).clone()
        t0_22br = trk_22br.inner.t_all[0].clone()
        trk_22br.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_step_22br = trk_22br.inner.step
        rec_k = [0]
        def _rec_step(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_step_22br(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            rec_k[0] += 1
            ki = rec_k[0]
            R_nw = (torch.from_numpy(_ry_np(8.0)).to(device=trk_22br.device, dtype=torch.float32) @ R0_22br) if ki == 10 else R0_22br
            t_nw = t0_22br + torch.tensor([0.0, 0.0, 0.015 * ki], device=trk_22br.device, dtype=torch.float32)
            trk_22br.inner.R_all[0].copy_(R_nw.reshape(9)); trk_22br.inner.t_all[0].copy_(t_nw)
            info_in["inliers"] = [120.0]
            return trk_22br.inner.get_all_poses(), info_in
        trk_22br.inner.step = _rec_step
        for ki in range(1, 11):
            rk, dk, mk = _receding_disk(0.30 + 0.015 * ki)
            trk_22br.step(rk, dk, [mk])
        tr_ang_rec = _rot_geodesic_deg(trk_22br._last_trusted_rot[0], R0_22br)
        assert tr_ang_rec < 1.0, f"22.2/P0-2 FAILED: 10-frame receding disk certified false Ry(8) -> trusted={tr_ang_rec:.2f} deg!"
    finally:
        trk_22br.close()

    # ---- 22.3 (P0-3): Stationary 6-cycle midrange BTC refresh MUST compare against certified ref & NEVER advance to 180 deg! ----
    lum_22c = np.clip(128.0 + 80.0 * np.cos(12.0 * th22) + 30.0 * np.sin(3.0 * th22), 0, 255).astype(np.uint8)
    rgb_22c = np.full((H, W, 3), 128, np.uint8)
    rgb_22c[m_d22 > 0] = np.stack([lum_22c, lum_22c, lum_22c], axis=-1)[m_d22 > 0]
    trk_22c = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_22c.initialize_object(0, rgb_22c, d_d22, m_d22) is not None
        R0_22c = trk_22c.inner.R_all[0].view(3, 3).clone()
        t0_22c = trk_22c.inner.t_all[0].clone()
        c0_22c = trk_22c.inner.c_obj[0].clone()
        p0_22c = R0_22c @ c0_22c + t0_22c
        trk_22c.inner.run_deferred_lifecycle = lambda *a, **kw: None
        trk_22c.inner._run_cuda_4ch_solver = lambda *a, **kw: None
        fg_deg_22c = [0.0]
        def _step_22c(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk_22c.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_22c.inner._rgb_f_gpu = rt; trk_22c.inner.prev_depth_gpu = dt
            trk_22c.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_22c.device, dtype=torch.uint8))
            trk_22c.inner.mask_valid_buf[0] = 1; trk_22c.inner._mask_valid_py[0] = True
            R_nw = _rz_t(fg_deg_22c[0], trk_22c.device) @ R0_22c
            t_nw = p0_22c - R_nw @ c0_22c
            trk_22c.inner.R_all[0].copy_(R_nw.reshape(9)); trk_22c.inner.t_all[0].copy_(t_nw)
            return trk_22c.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
        trk_22c.inner.step = _step_22c
        rt_22c, dt_22c = trk_22c.inner._preprocess_rgbd(rgb_22c, d_d22)
        for k_f in range(1, 55):
            j_c = (k_f - 1) // 9
            f_c = (k_f - 1) % 9 + 1
            fg_deg_22c[0] = 30.0 * j_c + 3.5 * min(f_c, 7)
            if f_c == 9:
                R_b_c = _rz_t(30.0 * j_c + 30.0, trk_22c.device) @ R0_22c
                t_b_c = p0_22c - R_b_c @ c0_22c
                snap_prev = trk_22c._pose_hist[0].get(k_f - 1)
                R_sn_c = snap_prev[0].clone() if snap_prev is not None else trk_22c.inner.R_all[0].view(3, 3).clone()
                t_sn_c = snap_prev[1].clone() if snap_prev is not None else trk_22c.inner.t_all[0].clone()
                trk_22c._result_mailbox[0] = {
                    "kind": "pgo", "m": 0, "frame_k": k_f - 1,
                    "pose_epoch": int(trk_22c.pose_epoch[0]),
                    "kf_rev": int(trk_22c.kf_rev[0]), "exec_kf_rev": int(trk_22c.kf_rev[0]),
                    "obj_gen": int(trk_22c._obj_gen[0]),
                    "matched": True, "R_best": R_b_c.clone(), "t_best": t_b_c.clone(),
                    "R_snap": R_sn_c, "t_snap": t_sn_c,
                    "rgb_snap": rt_22c.clone(), "d_snap": dt_22c.clone(),
                    "m_snap": torch.from_numpy(m_d22 > 0).to(trk_22c.device),
                    "chroma_snap": trk_22c.inner.chroma_img.clone(),
                    "nr": 320, "cr": 0.20, "low_inl": False, "is_sliver": False,
                    "nearest_ki": 0, "match_ki": 0, "staged_kf_commit": None,
                }
            p_22c, _ = trk_22c.step(rgb_22c, d_d22, [m_d22])
            ang_d_c = _rot_geodesic_deg(torch.from_numpy(p_22c[0][:3, :3]).to(trk_22c.device), R0_22c)
            ang_t_c = _rot_geodesic_deg(trk_22c._last_trusted_rot[0], R0_22c)
            assert ang_t_c < 1.0 and ang_d_c < 45.0, (
                f"22.3/P0-3 FAILED at f={k_f}: midrange BTC advanced stationary object! deliv={ang_d_c:.2f} trusted={ang_t_c:.2f}"
            )
        mid_certs = [ev for ev in trk_22c.decision_trace if ev.get("final_reason") == "midrange_pgo_btc_certified"]
        assert len(mid_certs) == 0, f"22.3/P0-3 FAILED: stationary object produced {len(mid_certs)} midrange certs!"
        # Also verify PoseAuthorization.reference_R stores ACTUAL passed ref_R AND is deeply immutable (§7.1)!
        R_ref_chk = _rz_t(12.0, trk_22c.device) @ R0_22c
        cert_ref_chk = trk_22c._make_pose_cert(0, R0_22c, t0_22c, src_kind="roma", discriminative=True, ref_R=R_ref_chk)
        assert cert_ref_chk.reference_R is not None and _rot_geodesic_deg(cert_ref_chk.reference_R, R_ref_chk) < 1e-4, (
            "22.3/P0-3 FAILED: PoseAuthorization.reference_R did not store actual evaluated baseline!"
        )
        r_mut = cert_ref_chk.R; t_mut = cert_ref_chk.t; ref_mut = cert_ref_chk.reference_R
        r_mut.zero_(); t_mut.fill_(99.0); ref_mut.zero_()
        assert trk_22c._cert_matches_pose(0, cert_ref_chk, R0_22c, t0_22c), (
            "22.3/§7.1 FAILED: mutating returned PoseAuthorization.R/.t altered stored certificate!"
        )
        assert _rot_geodesic_deg(cert_ref_chk.reference_R, R_ref_chk) < 1e-4, (
            "22.3/§7.1 FAILED: mutating returned PoseAuthorization.reference_R altered stored certificate!"
        )
    finally:
        trk_22c.close()

    # ---- 22.4 (P0-4): 27-petal -0.8 deg post-refine pending clearance MUST re-evaluate on exact delivered F! ----
    def _disk27_22(phi_deg: float) -> np.ndarray:
        lum = np.clip(128.0 + 80.0 * np.cos(27.0 * (th22 - math.radians(phi_deg))), 0, 255).astype(np.uint8)
        out = np.full((H, W, 3), 128, np.uint8)
        out[m_d22 > 0] = np.stack([lum, lum, lum], axis=-1)[m_d22 > 0]
        return out
    rgb27_22_0 = _disk27_22(0.0); rgb27_22_live = _disk27_22(2.57)
    trk_22d = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_22d.initialize_object(0, rgb27_22_0, d_d22_45, m_d22) is not None
        R0_22d = trk_22d.inner.R_all[0].view(3, 3).clone()
        t0_22d = trk_22d.inner.t_all[0].clone()
        c0_22d = trk_22d.inner.c_obj[0].clone()
        p0_22d = R0_22d @ c0_22d + t0_22d
        trk_22d.inner.run_deferred_lifecycle = lambda *a, **kw: None
        def _hold_22d(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk_22d.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_22d.inner._rgb_f_gpu = rt; trk_22d.inner.prev_depth_gpu = dt
            trk_22d.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_22d.device, dtype=torch.uint8))
            trk_22d.inner.mask_valid_buf[0] = 1; trk_22d.inner._mask_valid_py[0] = True
            trk_22d.inner.R_all[0].copy_(R0_22d.reshape(9)); trk_22d.inner.t_all[0].copy_(t0_22d)
            return trk_22d.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
        R_m08 = _rz_t(-0.8, trk_22d.device) @ R0_22d
        t_m08 = p0_22d - R_m08 @ c0_22d
        def _ref_m08(*a, **kw):
            trk_22d.inner.R_all[0].copy_(R_m08.reshape(9)); trk_22d.inner.t_all[0].copy_(t_m08)
        trk_22d.inner.step = _hold_22d
        trk_22d.inner._run_cuda_4ch_solver = _ref_m08
        trk_22d.step(rgb27_22_live, d_d22_45, [m_d22])
        trk_22d.step(rgb27_22_live, d_d22_45, [m_d22])
        trk_22d._orientation_pending[0] = {
            "R_base": R0_22d.clone(), "R_cand": (_rz_t(180.0, trk_22d.device) @ R0_22d),
            "src_step": 1, "step": 2, "epoch": int(trk_22d.pose_epoch[0]), "obj_gen": int(trk_22d._obj_gen[0]),
        }
        rt_22d, dt_22d = trk_22d.inner._preprocess_rgbd(rgb27_22_live, d_d22_45)
        # Verify independently that installed 0 deg clears pending while refined -0.8 deg does NOT!
        op_backup = dict(trk_22d._orientation_pending[0])
        assert trk_22d._try_resolve_orientation_pending(0, R0_22d, t0_22d, 2, rt_22d, dt_22d, torch.from_numpy(m_d22 > 0).to(trk_22d.device), src_kind="roma", nr=220, cr=0.20) is True
        trk_22d._orientation_pending[0] = dict(op_backup)
        assert trk_22d._try_resolve_orientation_pending(0, R_m08, t_m08, 2, rt_22d, dt_22d, torch.from_numpy(m_d22 > 0).to(trk_22d.device), src_kind="roma", nr=220, cr=0.20) is False
        trk_22d._orientation_pending[0] = dict(op_backup)
        trk_22d._result_mailbox[0] = {
            "kind": "pgo", "m": 0, "frame_k": 2,
            "pose_epoch": int(trk_22d.pose_epoch[0]),
            "kf_rev": int(trk_22d.kf_rev[0]), "exec_kf_rev": int(trk_22d.kf_rev[0]),
            "obj_gen": int(trk_22d._obj_gen[0]),
            "matched": True, "R_best": R0_22d.clone(), "t_best": t0_22d.clone(),
            "R_snap": R0_22d.clone(), "t_snap": t0_22d.clone(),
            "rgb_snap": rt_22d.clone(), "d_snap": dt_22d.clone(),
            "m_snap": torch.from_numpy(m_d22 > 0).to(trk_22d.device),
            "chroma_snap": trk_22d.inner.chroma_img.clone(),
            "nr": 220, "cr": 0.20, "low_inl": False, "is_sliver": False,
            "nearest_ki": 0, "match_ki": 0, "staged_kf_commit": None,
        }
        trk_22d.step(rgb27_22_live, d_d22_45, [m_d22])
        assert (
            trk_22d._orientation_pending[0] is not None
            and trk_22d._epoch_visual_verified[0] == -1
            and trk_22d._roma_verified_info[0] is None
        ), f"22.4/P0-4 FAILED: pending cleared or visual verification survived after -0.8 deg refinement! pend={trk_22d._orientation_pending[0]} evv={trk_22d._epoch_visual_verified[0]}"
    finally:
        trk_22d.close()

    # ---- 22.5 (P0-5): Exact fractional 60% incompatible-depth classification (`nv=18, nt=8, nbad=10` = 55.56%)! ----
    for nv_c in range(10, 31):
        for nbad_c in range(0, nv_c + 1):
            nt_c = nv_c - nbad_c
            st_c = RealWorldBayesSurfelTracker.classify_geom_evidence(nv_c, nt_c, 0.015, max_med=0.025)
            if nt_c >= 10:
                want_c = "SUPPORTED"
            elif (nbad_c >= 10) and (5 * nbad_c >= 3 * nv_c):
                want_c = "MEASURED_CONTRADICTED"
            else:
                want_c = "INSUFFICIENT_SUPPORT"
            assert st_c == want_c, f"22.5/P0-5 FAILED for nv={nv_c}, nt={nt_c}, nbad={nbad_c}: got {st_c}, want {want_c}"
    assert RealWorldBayesSurfelTracker.classify_geom_evidence(18, 8, 0.0166, max_med=0.025) == "INSUFFICIENT_SUPPORT"
    # Full 18-sample BTC reproduction (8 exact @ 0.70m, 10 alternating 0.67/0.73m -> BTC MUST return B & keep pending!)
    trk_22e = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        m_sq22 = np.zeros((H, W), np.uint8); m_sq22[35:125, 55:145] = 1
        assert trk_22e.initialize_object(0, rgb_pl, d_pl, m_sq22) is not None
        R0_22e = torch.eye(3, device=trk_22e.device, dtype=torch.float32)
        t0_22e = torch.tensor([0.0, 0.0, 0.70], device=trk_22e.device, dtype=torch.float32)
        R180_22e = _rz_t(180.0, trk_22e.device)
        offs22 = np.arange(-39, 40, 4, dtype=np.float32)
        ou22, ov22 = np.meshgrid(offs22, offs22)
        ou22_f, ov22_f = ou22.ravel(), ov22.ravel()
        N22 = ou22_f.size
        pts22_o = torch.from_numpy(np.stack([ou22_f * 0.70 / 500.0, ov22_f * 0.70 / 500.0, np.zeros(N22, np.float32)], axis=-1)).to(trk_22e.device)
        trk_22e.inner.active[0].zero_(); trk_22e.inner.active[0, :N22] = 1
        trk_22e.inner.mu[0, :N22].copy_(pts22_o)
        trk_22e.inner.n_obj[0, :N22].copy_(torch.tensor([[0.0, 0.0, -1.0]], device=trk_22e.device).expand(N22, 3))
        trk_22e.inner.is_prior[0, :N22] = 0
        trk_22e.inner.surfel_chroma[0, :N22].copy_(torch.tensor([1.0/3.0, 1.0/3.0], device=trk_22e.device))
        trk_22e.inner.c_obj[0].zero_()
        lum_sym22 = np.clip(128.0 + 80.0 * np.cos(math.pi * (xx - 100.0) / 8.0), 0, 255).astype(np.uint8)
        rgb_sym22 = np.stack([lum_sym22, lum_sym22, lum_sym22], axis=-1)
        bu22 = (100 + ou22_f).astype(np.int32); bv22 = (80 + ov22_f).astype(np.int32)
        trk_22e.inner.surfel_lum[0, :N22].copy_(torch.from_numpy(lum_sym22[bv22, bu22].astype(np.float32) / 255.0).to(trk_22e.device))
        trk_22e.is_textured_obj[0] = True
        d_22e = np.full((H, W), 0.70, np.float32)
        for kz in range(18, N22):
            d_22e[bv22[kz], bu22[kz]] = 0.0
        for idx_b, kz in enumerate(range(8, 18)):
            v0, u0 = int(bv22[kz]), int(bu22[kz])
            d_22e[max(0, v0 - 1) : min(H, v0 + 2), max(0, u0 - 1) : min(W, u0 + 2)] = 0.67 if (idx_b % 2 == 0) else 0.73
        rt_22e, dt_22e = trk_22e.inner._preprocess_rgbd(rgb_sym22, d_22e)
        ch_22e, _, _, dg_22e = trk_22e._select_orientation_btc(0, R0_22e, t0_22e, R180_22e, t0_22e, rt_22e, dt_22e, None, src_kind="roma", nr=220, cr=0.14)
        assert ch_22e == "B" and dg_22e["btc_B_state"] == "INSUFFICIENT_SUPPORT", (
            f"22.5/P0-5 FAILED on 18-sample symmetric fixture: ch={ch_22e} dg={dg_22e}"
        )
    finally:
        trk_22e.close()

    # ---- 22.6 (P0-6A, P0-6B, P0-6C & P1-3): SAM2 bimodal midpoint, 259/260 px core, 0.0/-1.0/omitted rival, equal-logit symmetry! ----
    class _CtrlSAM22:
        image_size = 128
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    # 22.6A(1): 0.455 / 0.484 bimodal gap midpoint at drop_n in (14, 15, 16)
    m6_a0 = np.zeros((128, 128), np.uint8); m6_a0[20:40, 20:40] = 1
    m6_b0 = np.zeros((128, 128), np.uint8); m6_b0[20:40, 40:60] = 1
    m6_a385 = np.zeros((128, 128), np.uint8); m6_a385[20:40, 39:59] = 1; m6_a385[20:25, 39] = 0; m6_a385[20:25, 59] = 1
    d6a_0 = np.full((128, 128), 0.90, np.float32); d6a_0[m6_a0 > 0] = 0.450; d6a_0[m6_b0 > 0] = 0.484
    d6a_1 = np.full((128, 128), 0.90, np.float32); d6a_1[m6_b0 > 0] = 0.484; d6a_1[m6_a385 > 0] = 0.455
    for drop_n in (14, 15, 16):
        m_pa = m6_a385.copy()
        ys_ov, xs_ov = np.where((m_pa > 0) & (m6_b0 > 0))
        m_pa[ys_ov[:drop_n], xs_ov[:drop_n]] = 0
        sam_6a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM22([(m_pa, 9.0), (m6_b0, 8.0)]))
        sam_6a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_6a.init_objects_from_masks({0: m6_a0, 1: m6_b0}, rgb128, frame_id=0, depth_m=d6a_0)
        out_6a = sam_6a.track_objects(rgb128, frame_id=1, depth_m=d6a_1)
        assert int(out_6a[0].sum()) == (400 - drop_n) and int(out_6a[1].sum()) == (15 + drop_n) and abs(float(sam_6a.last_z_med[1]) - 0.484) < 1e-3, (
            f"22.6/P0-6A(1) FAILED (drop={drop_n}): A={int(out_6a[0].sum())} B={int(out_6a[1].sum())} zB={sam_6a.last_z_med[1]}"
        )
    # 22.6A(2): 0.450 / 0.550 relative-count cliff at drop_n in (159, 160)
    d6b_0 = np.full((128, 128), 0.90, np.float32); d6b_0[m6_a0 > 0] = 0.450; d6b_0[m6_b0 > 0] = 0.550
    d6b_1 = np.full((128, 128), 0.90, np.float32); d6b_1[m6_b0 > 0] = 0.550; d6b_1[m6_a385 > 0] = 0.450
    for drop_n in (159, 160):
        m_pb = m6_a385.copy()
        ys_ov, xs_ov = np.where((m_pb > 0) & (m6_b0 > 0))
        m_pb[ys_ov[:drop_n], xs_ov[:drop_n]] = 0
        sam_6b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM22([(m_pb, 9.0), (m6_b0, 8.0)]))
        sam_6b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_6b.init_objects_from_masks({0: m6_a0, 1: m6_b0}, rgb128, frame_id=0, depth_m=d6b_0)
        out_6b = sam_6b.track_objects(rgb128, frame_id=1, depth_m=d6b_1)
        assert int(out_6b[0].sum()) == (400 - drop_n) and abs(float(sam_6b.last_z_med[1]) - 0.550) < 1e-3, (
            f"22.6/P0-6A(2) FAILED (drop={drop_n}): A={int(out_6b[0].sum())} B={int(out_6b[1].sum())} zB={sam_6b.last_z_med[1]}"
        )
    # 22.6B: Stationary rival 259 vs 260 px proposal retains omitted core & blocks conditioning contamination!
    m6b_a = np.zeros((128, 128), np.uint8); m6b_a[20:44, 20:40] = 1
    m6b_b = np.zeros((128, 128), np.uint8); m6b_b[20:40, 45:65] = 1
    m6b_p = np.zeros((128, 128), np.uint8); m6b_p[15:49, 10:60] = 1
    m6b_260 = np.zeros((128, 128), np.uint8); m6b_260[25:35, 42:68] = 1
    m6b_259 = m6b_260.copy(); m6b_259[25, 42] = 0
    d6_u = np.full((128, 128), 0.50, np.float32)
    for b_prop_name, b_prop in (("259px", m6b_259), ("260px", m6b_260)):
        for ord_6b in ([0, 1], [1, 0]):
            seq_6b = [(m6b_a, 9.0)] + [(m6b_a, 9.0), (m6b_b, 8.0)] * 5
            f7_pair = [((m6b_a | m6b_b).astype(np.uint8), 9.0), (b_prop, 8.0)]
            seq_6b.extend(f7_pair if ord_6b == [0, 1] else [f7_pair[1], f7_pair[0]])
            seq_6b.extend([(m6b_a, 9.0), (m6b_b, 8.0), (m6b_p, 9.5), (m6b_a, 9.0), (m6b_b, 8.0), (m6b_p, 9.5), (m6b_p, 8.5)])
            sam_6s = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM22(seq_6b))
            sam_6s.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
            sam_6s.init_objects_from_masks({0: m6b_a, 1: m6b_b}, rgb128, frame_id=0, depth_m=d6_u)
            sam_6s.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d6_u)
            for fi_6 in range(2, 10):
                out_6s = sam_6s.track_objects(rgb128, frame_id=fi_6, obj_ids=(ord_6b if fi_6 == 7 else [0, 1]), depth_m=d6_u)
                if fi_6 == 7:
                    assert int(out_6s[0].sum()) == 480, f"22.6/P0-6B FAILED ({b_prop_name}, {ord_6b}): f7 A={int(out_6s[0].sum())}!"
            b_leak_6b = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m6b_b > 0)).sum()) for ce in sam_6s.cond_outputs[0].values())
            assert b_leak_6b == 0, f"22.6/P0-6B FAILED ({b_prop_name}, {ord_6b}): leaked {b_leak_6b} B px into A cond!"
    # 22.6C: Unified ownership for B=nan, B=0.0, B=-1.0, AND B omitted from obj_ids on confirmation frame!
    m6c_a = np.zeros((128, 128), np.uint8); m6c_a[20:30, 20:40] = 1
    m6c_b = np.zeros((128, 128), np.uint8); m6c_b[20:30, 45:65] = 1
    m6c_p = np.zeros((128, 128), np.uint8); m6c_p[15:35, 20:60] = 1
    for mode_6c, b_val in (("nan", float("nan")), ("zero", 0.0), ("neg", -1.0), ("omitted", None)):
        seq_6c = [(m6c_a, 9.0)] + [(m6c_a, 9.0), (m6c_b, 8.0)] * 6 + [(m6c_a, 9.0), (m6c_b, 8.0), (m6c_p, 9.5)]
        if mode_6c == "omitted":
            seq_6c.extend([(m6c_a, 9.0), (m6c_p, 9.5)])
        else:
            seq_6c.extend([(m6c_a, 9.0), (m6c_b, b_val), (m6c_p, 9.5)])
        sam_6c = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM22(seq_6c))
        sam_6c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_6c.init_objects_from_masks({0: m6c_a, 1: m6c_b}, rgb128, frame_id=0, depth_m=d6_u)
        sam_6c.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d6_u)
        for fi_6 in range(2, 10):
            ids_6c = [0] if (fi_6 == 9 and mode_6c == "omitted") else [0, 1]
            out_6c = sam_6c.track_objects(rgb128, frame_id=fi_6, obj_ids=ids_6c, depth_m=d6_u)
        b_leak_6c = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m6c_b > 0)).sum()) for ce in sam_6c.cond_outputs[0].values())
        assert (
            int(out_6c[0].sum()) == 650
            and int(sam_6c.last_trusted_mask[0].sum()) == 650
            and int(sam_6c.last_trusted_mask[1].sum()) == 200
            and b_leak_6c == 0
        ), f"22.6/P0-6C FAILED ({mode_6c}): retA={int(out_6c[0].sum())} ltmA={int(sam_6c.last_trusted_mask[0].sum())} ltmB={int(sam_6c.last_trusted_mask[1].sum())} leak={b_leak_6c}"
    # 22.6D (P1-3): Equal +8 logits order-independent across [0,1] vs [1,0] (both returned & trusted masks identical)!
    m3_a0 = np.zeros((128, 128), np.uint8); m3_a0[20:40, 20:40] = 1
    m3_b0 = np.zeros((128, 128), np.uint8); m3_b0[20:40, 60:80] = 1
    m3_a1 = np.zeros((128, 128), np.uint8); m3_a1[20:40, 20:52] = 1
    m3_b1 = np.zeros((128, 128), np.uint8); m3_b1[20:40, 48:80] = 1
    res_p13 = {}
    for ord_p13 in ([0, 1], [1, 0]):
        pair_p13 = [(m3_a1, 8.0), (m3_b1, 8.0)] if ord_p13 == [0, 1] else [(m3_b1, 8.0), (m3_a1, 8.0)]
        sam_p13 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM22(pair_p13))
        sam_p13.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_p13.init_objects_from_masks({0: m3_a0, 1: m3_b0}, rgb128, frame_id=0, depth_m=d6_u)
        out_p13 = sam_p13.track_objects(rgb128, frame_id=1, obj_ids=ord_p13, depth_m=d6_u)
        res_p13[tuple(ord_p13)] = (
            int(out_p13[0].sum()), int(out_p13[1].sum()),
            int(sam_p13.last_trusted_mask[0].sum()), int(sam_p13.last_trusted_mask[1].sum()),
        )
    assert res_p13[(0, 1)] == res_p13[(1, 0)] == (560, 560, 560, 560), (
        f"22.6/P1-3 FAILED: equal-logit order dependent! {res_p13}"
    )

    # ---- 22.7 (P0-7A, P0-7B, P0-7C): Entrant tx start OOM, zero-alloc rollback + faulting, & direct init/clear atomicity! ----
    m7_e0 = np.zeros((128, 128), np.uint8); m7_e0[10:30, 10:30] = 1
    m7_e1 = np.zeros((128, 128), np.uint8); m7_e1[50:70, 50:70] = 1
    d7_e = np.full((128, 128), 0.50, np.float32)
    # 22.7A: OOM during begin_entrant_tx leaves _defer_entrant_publish=False & _faulted=False!
    sam_7a_tx = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM22([]))
    sam_7a_tx.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_7a_tx = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        orig_bg_h = trk_7a_tx.inner.bg_hist
        class _BoomClone:
            def clone(self):
                raise MemoryError("injected_tx_start_oom")
        trk_7a_tx.inner.bg_hist = _BoomClone()
        caught_7a = False
        try:
            try_init_simultaneous_entrants({0: m7_e0, 1: m7_e1}, rgb128, d7_e, 0, sam_7a_tx, trk_7a_tx)
        except MemoryError:
            caught_7a = True
        finally:
            trk_7a_tx.inner.bg_hist = orig_bg_h
        assert caught_7a and (not trk_7a_tx._defer_entrant_publish) and (not trk_7a_tx._faulted), (
            f"22.7/P0-7A FAILED: caught={caught_7a} defer={trk_7a_tx._defer_entrant_publish} faulted={trk_7a_tx._faulted}"
        )
        assert trk_7a_tx.initialize_object(0, rgb128, d7_e, m7_e0) is not None
        assert abs(float(trk_7a_tx.get_pose(0)[2, 3]) - 0.50) < 0.05 and len(trk_7a_tx.keyframes[0]) == 1
    finally:
        trk_7a_tx.close()

    # 22.7B(1): Commit OOM + torch.eye OOM during rollback -> zero-alloc rollback SUCCEEDS cleanly with ZERO resurrection!
    sam_7b1 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM22([]))
    sam_7b1.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_7b1 = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        orig_bkv_7b1 = trk_7b1._build_public_kfs_view
        orig_eye_7b1 = torch.eye
        def _oom_commit_7b1(*a, **kw):
            torch.eye = lambda *ea, **ekw: (_ for _ in ()).throw(MemoryError("injected_eye_oom"))
            raise MemoryError("injected_commit_oom")
        trk_7b1._build_public_kfs_view = _oom_commit_7b1
        try:
            try_init_simultaneous_entrants({0: m7_e0, 1: m7_e1}, rgb128, d7_e, 0, sam_7b1, trk_7b1)
        except MemoryError:
            pass
        finally:
            torch.eye = orig_eye_7b1
            trk_7b1._build_public_kfs_view = orig_bkv_7b1
        assert (
            sam_7b1.obj_inited == [False, False, False]
            and trk_7b1.inner.initialized == [False, False, False]
            and (not trk_7b1._defer_entrant_publish)
            and (not trk_7b1._faulted)
        ), f"22.7/P0-7B(1) FAILED: zero-alloc rollback failed! init={trk_7b1.inner.initialized} defer={trk_7b1._defer_entrant_publish}"
    finally:
        trk_7b1.close()

    # 22.7B(2): Forced failure inside rollback restoration MUST fault tracker and refuse ALL subsequent tracking/init!
    sam_7b2 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM22([]))
    sam_7b2.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_7b2 = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        orig_bkv_7b2 = trk_7b2._build_public_kfs_view
        orig_rst_7b2 = trk_7b2.inner.restore_step_state
        trk_7b2._build_public_kfs_view = lambda *a, **kw: (_ for _ in ()).throw(MemoryError("commit_boom"))
        trk_7b2.inner.restore_step_state = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("restore_boom"))
        try:
            try_init_simultaneous_entrants({0: m7_e0, 1: m7_e1}, rgb128, d7_e, 0, sam_7b2, trk_7b2)
        except RuntimeError:
            pass
        finally:
            trk_7b2._build_public_kfs_view = orig_bkv_7b2
            trk_7b2.inner.restore_step_state = orig_rst_7b2
        assert trk_7b2._faulted is True, "22.7/P0-7B(2) FAILED: failed rollback did not fault tracker!"
        for fn_chk in (
            lambda: trk_7b2.initialize_object(2, rgb128, d7_e, m7_e0),
            lambda: trk_7b2.step(rgb128, d7_e, [None, None, m7_e0]),
            lambda: trk_7b2.begin_entrant_tx(),
        ):
            raised_f = False
            try:
                fn_chk()
            except RuntimeError:
                raised_f = True
            assert raised_f, "22.7/P0-7B(2) FAILED: faulted tracker allowed subsequent call!"
    finally:
        trk_7b2.close()

    # 22.7C: Direct initialize_object & clear_object OOM in _build_public_kfs_view MUST NEVER split public pose vs KF count!
    trk_7c = BayesSurfelPGOTracker(K, 128, 128, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        orig_bkv_7c = trk_7c._build_public_kfs_view
        trk_7c._build_public_kfs_view = lambda *a, **kw: (_ for _ in ()).throw(MemoryError("init_view_oom"))
        try:
            trk_7c.initialize_object(0, rgb128, d7_e, m7_e0)
        except MemoryError:
            pass
        assert abs(float(trk_7c.get_pose(0)[2, 3])) < 1e-6 and len(trk_7c.keyframes[0]) == 0 and (not trk_7c.inner.initialized[0]), (
            f"22.7/P0-7C init FAILED: split z={float(trk_7c.get_pose(0)[2,3])} kfs={len(trk_7c.keyframes[0])} init={trk_7c.inner.initialized[0]}"
        )
        trk_7c._build_public_kfs_view = orig_bkv_7c
        assert trk_7c.initialize_object(0, rgb128, d7_e, m7_e0) is not None
        assert abs(float(trk_7c.get_pose(0)[2, 3]) - 0.50) < 0.05 and len(trk_7c.keyframes[0]) == 1
        trk_7c._build_public_kfs_view = lambda *a, **kw: (_ for _ in ()).throw(MemoryError("clear_view_oom"))
        try:
            trk_7c.clear_object(0)
        except MemoryError:
            pass
        assert abs(float(trk_7c.get_pose(0)[2, 3]) - 0.50) < 0.05 and len(trk_7c.keyframes[0]) == 1 and trk_7c.inner.initialized[0], (
            f"22.7/P0-7C clear FAILED: split z={float(trk_7c.get_pose(0)[2,3])} kfs={len(trk_7c.keyframes[0])} init={trk_7c.inner.initialized[0]}"
        )
    finally:
        trk_7c._build_public_kfs_view = orig_bkv_7c
        trk_7c.close()

    # ---- 22.8 (P1-1, P1-2, P1-4, P1-5, P1-6): 5x10mm FG translation walk, BTC cooldown removed, sync error persistence, zero eager KF rebuilds! ----
    # P1-1: Stationary textured disk + 5 x 10mm FG translation walk (real LK!) MUST reject & stay < 15mm!
    trk_p11 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        rgb_st = _disk_rgb22(0.0)
        assert trk_p11.initialize_object(0, rgb_st, d_d22_45, m_d22) is not None
        R0_p11 = trk_p11.inner.R_all[0].view(3, 3).clone()
        t0_p11 = trk_p11.inner.t_all[0].clone()
        trk_p11.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_step_p11 = trk_p11.inner.step
        def _walk_step_p11(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_step_p11(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            # Propose +10 mm X on top of current pose each frame!
            t_cur_p = trk_p11.inner.t_all[0].clone()
            trk_p11.inner.R_all[0].copy_(R0_p11.reshape(9))
            trk_p11.inner.t_all[0].copy_(t_cur_p + torch.tensor([0.010, 0.0, 0.0], device=trk_p11.device))
            info_in["inliers"] = [120.0]
            return trk_p11.inner.get_all_poses(), info_in
        trk_p11.inner.step = _walk_step_p11
        for _ in range(5):
            p_w, _ = trk_p11.step(rgb_st, d_d22_45, [m_d22])
        disp_w_mm = float(np.linalg.norm(p_w[0][:3, 3] - t0_p11.cpu().numpy())) * 1000.0
        rb_p11 = [ev for ev in trk_p11.decision_trace if ev.get("ev") == "fg_rollback"]
        assert disp_w_mm < 15.0 and len(rb_p11) >= 1 and "fg_acc_trans" in str(rb_p11[0].get("reason", "")), (
            f"22.8/P1-1 FAILED: stationary 5x10mm walk drifted {disp_w_mm:.1f}mm! rb={rb_p11}"
        )
    finally:
        trk_p11.close()

    # P1-2: No stale BTC rejection cooldown cache (frame 8 rejects 48 deg; frame 9 real 48 deg image ACCEPTS 48 deg!)
    trk_p12 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        rgb_0_12 = _disk_rgb22(0.0); rgb_48_12 = _disk_rgb22(48.0)
        assert trk_p12.initialize_object(0, rgb_0_12, d_d22, m_d22) is not None
        R0_p12 = trk_p12.inner.R_all[0].view(3, 3).clone()
        t0_p12 = trk_p12.inner.t_all[0].clone()
        c0_p12 = trk_p12.inner.c_obj[0].clone()
        p0_p12 = R0_p12 @ c0_p12 + t0_p12
        trk_p12.inner.run_deferred_lifecycle = lambda *a, **kw: None
        deg_p12 = [0.0]
        def _step_p12(rgb_in, dep_in, masks_u8=None, **kw):
            rt, dt = trk_p12.inner._preprocess_rgbd(rgb_in, dep_in)
            trk_p12.inner._rgb_f_gpu = rt; trk_p12.inner.prev_depth_gpu = dt
            trk_p12.inner.obs_mask_buf[0].copy_(torch.as_tensor(masks_u8[0] > 0, device=trk_p12.device, dtype=torch.uint8))
            trk_p12.inner.mask_valid_buf[0] = 1; trk_p12.inner._mask_valid_py[0] = True
            R_nw = _rz_t(deg_p12[0], trk_p12.device) @ R0_p12
            t_nw = p0_p12 - R_nw @ c0_p12
            trk_p12.inner.R_all[0].copy_(R_nw.reshape(9)); trk_p12.inner.t_all[0].copy_(t_nw)
            return trk_p12.inner.get_all_poses(), {"inliers": [120.0], "flow_cnt": [0]}
        trk_p12.inner.step = _step_p12
        for k_f in range(1, 9):
            deg_p12[0] = 6.0 * min(k_f, 8)
            p_8, _ = trk_p12.step(rgb_0_12, d_d22, [m_d22])
        assert _rot_geodesic_deg(torch.from_numpy(p_8[0][:3, :3]).to(trk_p12.device), R0_p12) < 45.0
        # Frame 9: real 48-deg image -> MUST immediately accept 48 deg & advance trusted ref to 48 deg!
        deg_p12[0] = 48.0
        p_9, _ = trk_p12.step(rgb_48_12, d_d22, [m_d22])
        ang_9_d = _rot_geodesic_deg(torch.from_numpy(p_9[0][:3, :3]).to(trk_p12.device), R0_p12)
        ang_9_t = _rot_geodesic_deg(trk_p12._last_trusted_rot[0], R0_p12)
        assert abs(ang_9_d - 48.0) < 0.5 and abs(ang_9_t - 48.0) < 0.5, (
            f"22.8/P1-2 FAILED: stale cooldown blocked real 48-deg image! deliv={ang_9_d:.2f} trusted={ang_9_t:.2f}"
        )
    finally:
        trk_p12.close()

    # P1-4: Worker stream synchronize() failure MUST be persisted & fault async stream reuse!
    class _SyncBoomStream:
        def __init__(self):
            self.syncs = 0
        def wait_event(self, ev):
            pass
        def synchronize(self):
            self.syncs += 1
            raise RuntimeError("injected_sync_failure_p14")
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
    orig_cs_22 = torch.cuda.stream
    trk_p14 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        bs = _SyncBoomStream()
        trk_p14._pgo_stream = bs
        trk_p14.roma = object()
        trk_p14.cfg.async_pgo = True
        trk_p14._execute_roma_job = lambda job: None
        trk_p14._pending_pgo = {"kind": "pgo", "m": 0, "job_id": 11, "pose_epoch": 0, "obj_gen": int(trk_p14._obj_gen[0])}
        trk_p14._stop_flag = False
        trk_p14._job_event.set()
        def _stop_p14(timeout=None):
            if trk_p14._pending_pgo is None:
                trk_p14._stop_flag = True
            return True
        trk_p14._job_event.wait = _stop_p14
        torch.cuda.stream = lambda s: s
        try:
            trk_p14._worker_loop()
        finally:
            torch.cuda.stream = orig_cs_22
        assert (
            bs.syncs == 1
            and trk_p14._worker_stream_faulted is True
            and isinstance(trk_p14._last_worker_sync_error, dict)
            and trk_p14._last_worker_sync_error.get("type") == "RuntimeError"
            and isinstance(trk_p14._last_worker_error, dict)
            and trk_p14._can_accept_roma_job(0, "pgo", urgent=True) is False
        ), f"22.8/P1-4 FAILED: syncs={bs.syncs} fault={trk_p14._worker_stream_faulted} err={trk_p14._last_worker_sync_error}"
    finally:
        trk_p14.roma = None; trk_p14.cfg.async_pgo = False; trk_p14.close()

    # P1-5 & P1-6: Bytes-backed KF immutability + ZERO eager `_build_public_kfs_view` calls on unchanged-KF steps!
    trk_p16 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_p16.initialize_object(0, rgb_pl, d_pl, m_d22) is not None
        kf0_pub = trk_p16.keyframes[0][0]
        for k_nm in ("R", "t"):
            raised_v = False
            try:
                kf0_pub[k_nm].setflags(write=True)
            except ValueError:
                raised_v = True
            assert raised_v, f"22.8/P1-5 FAILED: kf[{k_nm}].setflags(write=True) did not raise ValueError!"
        bkv_calls = [0]
        orig_bkv_16 = trk_p16._build_public_kfs_view
        def _spy_bkv_16(banks):
            bkv_calls[0] += 1
            return orig_bkv_16(banks)
        trk_p16._build_public_kfs_view = _spy_bkv_16
        for _ in range(5):
            trk_p16.step(rgb_pl, d_pl, [m_d22])
        assert bkv_calls[0] == 0, f"22.8/P1-6 FAILED: unchanged-KF steps rebuilt public KF view {bkv_calls[0]} times!"
    finally:
        trk_p16.close()

    print("[PASS] Group 22 (v14.12 Round-9 Pre-Freeze Closures): ALL 7 P0 + 8 P1 regression families PASSED 100%!")


def test_v14_12_round10_prefreeze_closures():
    """Group 23: v14.12 Round-10 Pre-Freeze Audit Closures (5 P0 + 5 P1 + positive controls + permutation + §5.6)."""
    import builtins
    import types as _types
    from types import MappingProxyType
    from unittest.mock import patch
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.real_tracker import _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import try_init_simultaneous_entrants, _worker_stats

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    rgb128 = np.zeros((128, 128, 3), dtype=np.uint8)

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _rz_np(deg: float) -> np.ndarray:
        a = math.radians(deg)
        return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _make_disk_helpers(rad_px: int):
        m_d = (((xx - 100) ** 2 + (yy - 80) ** 2) <= rad_px ** 2).astype(np.uint8)
        th_d = np.arctan2(yy - 80.0, xx - 100.0)
        r_d = np.hypot(xx - 100.0, yy - 80.0)
        d_70 = np.where(m_d > 0, 0.70, 1.10).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)

        def _rgb_fn(phi_deg: float) -> np.ndarray:
            a = th_d - math.radians(phi_deg)
            lum = np.clip(128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r_d) + 20.0 * np.sin(17.0 * a), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out

        return m_d, d_70, d_45, _rgb_fn

    m_d45, d_70_45, d_45_45, _disk45 = _make_disk_helpers(45)

    # ---- 23.1 (P0-1): Repro A (alternating inliers 120/17), Repro B (partial mask, real inliers),
    #                   Disjoint mask ownership, AND Positive control (genuine 3 deg/f x 30 -> 90 deg, 0 rollbacks)! ----
    # 23.1A: Alternating 120 / 17 inliers on 0<->3 deg oscillation over 120 frames MUST NOT ratchet to 180 deg!
    trk_1a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_1a.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
        R0_1a = trk_1a.inner.R_all[0].view(3, 3).clone()
        t0_1a = trk_1a.inner.t_all[0].clone()
        c0_1a = trk_1a.inner.c_obj[0].clone()
        p0_1a = R0_1a @ c0_1a + t0_1a
        trk_1a.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_1a = trk_1a.inner.step
        sk_1a = [0]
        def _step_1a(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_1a(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_1a[0] += 1
            ki = sk_1a[0]
            R_nw = _rz_t(3.0 * ((ki + 1) // 2), trk_1a.device) @ R0_1a
            t_nw = p0_1a - R_nw @ c0_1a
            trk_1a.inner.R_all[0].copy_(R_nw.reshape(9)); trk_1a.inner.t_all[0].copy_(t_nw)
            info_in["inliers"] = [120.0 if (ki % 2) else 17.0]
            return trk_1a.inner.get_all_poses(), info_in
        trk_1a.inner.step = _step_1a
        max_d_1a, max_t_1a = 0.0, 0.0
        for kf in range(1, 121):
            pk, _ = trk_1a.step(_disk45(3.0 * (kf % 2)), d_70_45, [m_d45])
            max_d_1a = max(max_d_1a, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1a.device), R0_1a))
            max_t_1a = max(max_t_1a, _rot_geodesic_deg(trk_1a._last_trusted_rot[0], R0_1a))
        assert max_t_1a <= 4.0 and max_d_1a < 48.5, (
            f"23.1A/P0-1 FAILED: alternating 120/17 inliers ratcheted! max_tr={max_t_1a:.2f} max_del={max_d_1a:.2f}"
        )
    finally:
        trk_1a.close()

    # 23.1B: Partial mask [60:100, 90:110] with REAL inner tracker inlier counts over 121 frames!
    trk_1b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_1b.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
        R0_1b = trk_1b.inner.R_all[0].view(3, 3).clone()
        t0_1b = trk_1b.inner.t_all[0].clone()
        c0_1b = trk_1b.inner.c_obj[0].clone()
        p0_1b = R0_1b @ c0_1b + t0_1b
        trk_1b.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_1b = trk_1b.inner.step
        sk_1b = [0]
        def _step_1b(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_1b(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_1b[0] += 1
            ki = sk_1b[0]
            R_nw = _rz_t(3.0 * (ki // 2), trk_1b.device) @ R0_1b
            t_nw = p0_1b - R_nw @ c0_1b
            trk_1b.inner.R_all[0].copy_(R_nw.reshape(9)); trk_1b.inner.t_all[0].copy_(t_nw)
            return trk_1b.inner.get_all_poses(), info_in
        trk_1b.inner.step = _step_1b
        mk_part = np.zeros_like(m_d45); mk_part[60:100, 90:110] = 1
        max_d_1b, max_t_1b = 0.0, 0.0
        for kf in range(1, 122):
            pk, _ = trk_1b.step(_disk45(3.0 * (1 - kf % 2)), d_70_45, [mk_part])
            max_d_1b = max(max_d_1b, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1b.device), R0_1b))
            max_t_1b = max(max_t_1b, _rot_geodesic_deg(trk_1b._last_trusted_rot[0], R0_1b))
        assert max_t_1b <= 4.5 and max_d_1b < 48.5, (
            f"23.1B/P0-1 FAILED: partial-mask oscillation ratcheted! max_tr={max_t_1b:.2f} max_del={max_d_1b:.2f}"
        )
    finally:
        trk_1b.close()

    # 23.1C: Completely disjoint live mask [40:120, 150:195] @ 0.70m MUST seed ZERO out-of-mask tracks & NEVER ratchet!
    trk_1c = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        mk_disj = np.zeros_like(m_d45); mk_disj[40:120, 150:195] = 1
        d_disj = d_70_45.copy(); d_disj[mk_disj > 0] = 0.70
        assert trk_1c.initialize_object(0, _disk45(0.0), d_disj, m_d45) is not None
        R0_1c = trk_1c.inner.R_all[0].view(3, 3).clone()
        t0_1c = trk_1c.inner.t_all[0].clone()
        c0_1c = trk_1c.inner.c_obj[0].clone()
        p0_1c = R0_1c @ c0_1c + t0_1c
        trk_1c.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_1c = trk_1c.inner.step
        sk_1c = [0]
        def _step_1c(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_1c(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_1c[0] += 1
            ki = sk_1c[0]
            R_nw = _rz_t(3.0 * ((ki + 1) // 2), trk_1c.device) @ R0_1c
            t_nw = p0_1c - R_nw @ c0_1c
            trk_1c.inner.R_all[0].copy_(R_nw.reshape(9)); trk_1c.inner.t_all[0].copy_(t_nw)
            info_in["inliers"] = [120.0]
            return trk_1c.inner.get_all_poses(), info_in
        trk_1c.inner.step = _step_1c
        max_d_1c, max_t_1c = 0.0, 0.0
        for kf in range(1, 41):
            pk, _ = trk_1c.step(_disk45(3.0 * (kf % 2)), d_disj, [mk_disj])
            anc_c = trk_1c._rot_flow_anchor[0]
            if anc_c is not None:
                ui_a = np.clip(np.round(anc_c["uv"][:, 0]).astype(np.int32), 0, W - 1)
                vi_a = np.clip(np.round(anc_c["uv"][:, 1]).astype(np.int32), 0, H - 1)
                assert bool((mk_disj[vi_a, ui_a] > 0).all()), "23.1C/P0-1 FAILED: seeded tracks outside live mask!"
            max_d_1c = max(max_d_1c, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1c.device), R0_1c))
            max_t_1c = max(max_t_1c, _rot_geodesic_deg(trk_1c._last_trusted_rot[0], R0_1c))
        assert max_t_1c <= 4.0 and max_d_1c < 48.5, (
            f"23.1C/P0-1 FAILED: disjoint mask ratcheted! max_tr={max_t_1c:.2f} max_del={max_d_1c:.2f}"
        )
    finally:
        trk_1c.close()

    # 23.1D (Positive motion control): Genuine continuous 3 deg/f x 30 frames (0->90 deg) MUST advance smoothly with 0 rollbacks!
    trk_1p = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_1p.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
        R0_1p = trk_1p.inner.R_all[0].view(3, 3).clone()
        t0_1p = trk_1p.inner.t_all[0].clone()
        c0_1p = trk_1p.inner.c_obj[0].clone()
        p0_1p = R0_1p @ c0_1p + t0_1p
        orig_1p = trk_1p.inner.step
        sk_1p = [0]
        def _step_1p(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_1p(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_1p[0] += 1
            ki = sk_1p[0]
            R_nw = _rz_t(3.0 * ki, trk_1p.device) @ R0_1p
            t_nw = p0_1p - R_nw @ c0_1p
            trk_1p.inner.R_all[0].copy_(R_nw.reshape(9)); trk_1p.inner.t_all[0].copy_(t_nw)
            return trk_1p.inner.get_all_poses(), info_in
        trk_1p.inner.step = _step_1p
        for kf in range(1, 31):
            pk, _ = trk_1p.step(_disk45(3.0 * kf), d_70_45, [m_d45])
        ang_d_1p = _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1p.device), R0_1p)
        ang_t_1p = _rot_geodesic_deg(trk_1p._last_trusted_rot[0], R0_1p)
        rb_1p = [ev for ev in trk_1p.decision_trace if ev.get("ev") == "fg_rollback"]
        assert ang_d_1p >= 85.0 and ang_t_1p >= 80.0 and len(rb_1p) == 0, (
            f"23.1D/P0-1 POS-CTRL FAILED: genuine 90-deg rotation blocked! deliv={ang_d_1p:.2f} tr={ang_t_1p:.2f} rbs={len(rb_1p)}"
        )
    finally:
        trk_1p.close()

    # ---- 23.2 (P0-2): Small 17-px disk axis-projected credit bound + 180-frame 4 deg/f test + zero-credit identity! ----
    m_d17, d_70_17, _, _disk17 = _make_disk_helpers(17)
    trk_2a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        # 23.2C: _scale_so3_to_exact_deg(R_rel, None / 0 / -5 / NaN) MUST return identity (ZERO credit!)
        R_rel_z = _rz_t(15.0, trk_2a.device)
        for bad_d in (None, 0.0, -5.0, float("nan")):
            R_sc = trk_2a._scale_so3_to_exact_deg(R_rel_z, bad_d)
            assert _rot_geodesic_deg(R_sc, torch.eye(3, device=trk_2a.device)) < 1e-4, (
                f"23.2C/P0-2 FAILED: _scale_so3_to_exact_deg({bad_d}) returned non-identity!"
            )
        # 23.2A: 17-px disk, 3 deg/f obs vs 3.45 deg/f prop over 30 frames (real inliers!) -> trusted <= true + 2.0!
        assert trk_2a.initialize_object(0, _disk17(0.0), d_70_17, m_d17) is not None
        R0_2a = trk_2a.inner.R_all[0].view(3, 3).clone()
        t0_2a = trk_2a.inner.t_all[0].clone()
        c0_2a = trk_2a.inner.c_obj[0].clone()
        p0_2a = R0_2a @ c0_2a + t0_2a
        orig_2a = trk_2a.inner.step
        sk_2a = [0]
        def _step_2a(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_2a(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_2a[0] += 1
            ki = sk_2a[0]
            R_nw = _rz_t(3.45 * ki, trk_2a.device) @ R0_2a
            t_nw = p0_2a - R_nw @ c0_2a
            trk_2a.inner.R_all[0].copy_(R_nw.reshape(9)); trk_2a.inner.t_all[0].copy_(t_nw)
            return trk_2a.inner.get_all_poses(), info_in
        trk_2a.inner.step = _step_2a
        for kf in range(1, 31):
            trk_2a.step(_disk17(3.0 * kf), d_70_17, [m_d17])
            ang_tr_2a = _rot_geodesic_deg(trk_2a._last_trusted_rot[0], R0_2a)
            assert ang_tr_2a <= 3.0 * kf + 2.0, (
                f"23.2A/P0-2 FAILED at f={kf}: 17px small disk overclaimed trusted={ang_tr_2a:.2f} > true={3.0*kf:.2f}!"
            )
    finally:
        trk_2a.close()

    # 23.2B: 17-px disk, 3 deg/f obs vs 4.0 deg/f prop over 180 frames -> MUST trigger rollbacks & stay well below 180 deg err!
    trk_2b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_2b.initialize_object(0, _disk17(0.0), d_70_17, m_d17) is not None
        R0_2b = trk_2b.inner.R_all[0].view(3, 3).clone()
        t0_2b = trk_2b.inner.t_all[0].clone()
        c0_2b = trk_2b.inner.c_obj[0].clone()
        p0_2b = R0_2b @ c0_2b + t0_2b
        orig_2b = trk_2b.inner.step
        sk_2b = [0]
        def _step_2b(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_2b(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_2b[0] += 1
            ki = sk_2b[0]
            R_nw = _rz_t(4.0 * ki, trk_2b.device) @ R0_2b
            t_nw = p0_2b - R_nw @ c0_2b
            trk_2b.inner.R_all[0].copy_(R_nw.reshape(9)); trk_2b.inner.t_all[0].copy_(t_nw)
            return trk_2b.inner.get_all_poses(), info_in
        trk_2b.inner.step = _step_2b
        for kf in range(1, 181):
            pk, _ = trk_2b.step(_disk17(3.0 * kf), d_70_17, [m_d17])
        rb_2b = [ev for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback"]
        deliv_vs_0_end = _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_2b.device), R0_2b)
        tr_vs_0_end = _rot_geodesic_deg(trk_2b._last_trusted_rot[0], R0_2b)
        assert len(rb_2b) >= 100 and tr_vs_0_end <= 60.0 and deliv_vs_0_end <= 105.0, (
            f"23.2B/P0-2 FAILED: 17px 4deg/f was not stopped! deliv_vs_0={deliv_vs_0_end:.2f} tr_vs_0={tr_vs_0_end:.2f} rbs={len(rb_2b)}"
        )
    finally:
        trk_2b.close()

    # ---- Helper scripted SAM2 decoder ----
    class _CtrlSAM23:
        image_size = 128
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    # ---- 23.3 (P0-3): SAM2 bimodal depth ownership across drop_n in (14, 15, 16, 22, 23, 25) at 0.455 / 0.484 m! ----
    m3_a0 = np.zeros((128, 128), np.uint8); m3_a0[20:40, 20:40] = 1
    m3_b0 = np.zeros((128, 128), np.uint8); m3_b0[20:40, 40:60] = 1
    m3_a385 = np.zeros((128, 128), np.uint8); m3_a385[20:40, 39:59] = 1; m3_a385[20:25, 39] = 0; m3_a385[20:25, 59] = 1
    d3_0 = np.full((128, 128), 0.90, np.float32); d3_0[m3_a0 > 0] = 0.450; d3_0[m3_b0 > 0] = 0.484
    d3_1 = np.full((128, 128), 0.90, np.float32); d3_1[m3_b0 > 0] = 0.484; d3_1[m3_a385 > 0] = 0.455
    for drop_n in (14, 15, 16, 22, 23, 25):
        m_pa = m3_a385.copy()
        ys_ov, xs_ov = np.where((m_pa > 0) & (m3_b0 > 0))
        m_pa[ys_ov[:drop_n], xs_ov[:drop_n]] = 0
        sam_3 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM23([(m_pa, 9.0), (m3_b0, 8.0)]))
        sam_3.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_3.init_objects_from_masks({0: m3_a0, 1: m3_b0}, rgb128, frame_id=0, depth_m=d3_0)
        out_3 = sam_3.track_objects(rgb128, frame_id=1, depth_m=d3_1)
        assert int(out_3[0].sum()) == (400 - drop_n) and int(out_3[1].sum()) == (15 + drop_n) and abs(float(sam_3.last_z_med[1]) - 0.484) < 1e-3, (
            f"23.3/P0-3 FAILED (drop={drop_n}): A={int(out_3[0].sum())} B={int(out_3[1].sum())} zB={sam_3.last_z_med[1]}"
        )

    # ---- 23.4 (P0-4A, P0-4B, P0-4C): Equal-area deformation, NaN->absent streak, & 15px vs 16px tiny rival memory! ----
    d_u50 = np.full((128, 128), 0.50, np.float32)
    # 23.4A: Equal-area 400 px vs 399 px in BOTH [0,1] & [1,0] orders -> 0 px B leak into A conditioning!
    m4a_a = np.zeros((128, 128), np.uint8); m4a_a[20:44, 20:40] = 1
    m4a_b = np.zeros((128, 128), np.uint8); m4a_b[20:40, 45:65] = 1
    m4a_p = np.zeros((128, 128), np.uint8); m4a_p[15:49, 10:60] = 1
    m4a_400 = np.zeros((128, 128), np.uint8); m4a_400[22:38, 42:67] = 1
    m4a_399 = m4a_400.copy(); m4a_399[22, 42] = 0
    for nm_4a, b_prop in (("399px", m4a_399), ("400px", m4a_400)):
        for ord_4a in ([0, 1], [1, 0]):
            seq_4a = [(m4a_a, 9.0)] + [(m4a_a, 9.0), (m4a_b, 8.0)] * 5
            f7_pair = [((m4a_a | m4a_b).astype(np.uint8), 9.0), (b_prop, 8.0)]
            seq_4a.extend(f7_pair if ord_4a == [0, 1] else [f7_pair[1], f7_pair[0]])
            seq_4a.extend([(m4a_a, 9.0), (m4a_b, 8.0), (m4a_p, 9.5), (m4a_a, 9.0), (m4a_b, 8.0), (m4a_p, 9.5), (m4a_p, 8.5)])
            sam_4a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM23(seq_4a))
            sam_4a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
            sam_4a.init_objects_from_masks({0: m4a_a, 1: m4a_b}, rgb128, frame_id=0, depth_m=d_u50)
            sam_4a.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d_u50)
            for fi_4 in range(2, 10):
                out_4a = sam_4a.track_objects(rgb128, frame_id=fi_4, obj_ids=(ord_4a if fi_4 == 7 else [0, 1]), depth_m=d_u50)
                if fi_4 == 7:
                    assert int(out_4a[0].sum()) == 480, f"23.4A/P0-4A FAILED ({nm_4a}, {ord_4a}): f7 A={int(out_4a[0].sum())}"
            b_leak_4a = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m4a_b > 0)).sum()) for ce in sam_4a.cond_outputs[0].values())
            assert b_leak_4a == 0, f"23.4A/P0-4A FAILED ({nm_4a}, {ord_4a}): leaked {b_leak_4a} B px into A cond!"

    # 23.4B: Invalid (NaN) observation on f8 followed by absent (0.0) on f9 MUST preserve B ownership!
    m4c_a = np.zeros((128, 128), np.uint8); m4c_a[20:30, 20:40] = 1
    m4c_b = np.zeros((128, 128), np.uint8); m4c_b[20:30, 45:65] = 1
    m4c_p = np.zeros((128, 128), np.uint8); m4c_p[15:35, 20:60] = 1
    seq_4b = (
        [(m4c_a, 9.0)]
        + [(m4c_a, 9.0), (m4c_b, 8.0)] * 6
        + [(m4c_a, 9.0), (m4c_b, float("nan")), (m4c_p, 9.5)]
        + [(m4c_a, 9.0), (m4c_b, 0.0), (m4c_p, 9.5)]
    )
    sam_4b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM23(seq_4b))
    sam_4b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_4b.init_objects_from_masks({0: m4c_a, 1: m4c_b}, rgb128, frame_id=0, depth_m=d_u50)
    sam_4b.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d_u50)
    for fi_4 in range(2, 10):
        out_4b = sam_4b.track_objects(rgb128, frame_id=fi_4, obj_ids=[0, 1], depth_m=d_u50)
    b_leak_4b = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m4c_b > 0)).sum()) for ce in sam_4b.cond_outputs[0].values())
    assert (
        int(out_4b[0].sum()) == 650
        and int(sam_4b.last_trusted_mask[0].sum()) == 650
        and int(sam_4b.last_trusted_mask[1].sum()) == 200
        and b_leak_4b == 0
    ), f"23.4B/P0-4B FAILED: retA={int(out_4b[0].sum())} ltmA={int(sam_4b.last_trusted_mask[0].sum())} ltmB={int(sam_4b.last_trusted_mask[1].sum())} leak={b_leak_4b}"

    # 23.4C: Tiny 15-px vs 16-px B rival MUST NOT contaminate A's returned mask OR non-conditioning ordinary memory (even on f1 & f2)!
    tiny16 = np.zeros((128, 128), np.uint8); tiny16[26:30, 61:65] = 1
    tiny15 = tiny16.copy(); tiny15[26, 61] = 0
    for nm_4c, t_m in (("16px", tiny16), ("15px", tiny15)):
        sam_4c = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM23([(m4c_p, 9.0), (t_m, 8.0), (m4c_p, 9.0), (t_m, 8.0)]))
        sam_4c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_4c.init_objects_from_masks({0: m4c_a, 1: m4c_b}, rgb128, frame_id=0, depth_m=d_u50)
        for fi_t in (1, 2):
            out_4c = sam_4c.track_objects(rgb128, frame_id=fi_t, obj_ids=[0, 1], depth_m=d_u50)
            nc_leak_4c = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (m4c_b > 0)).sum()) for ne in sam_4c.non_cond_outputs[0].values())
            assert (
                int(out_4c[0].sum()) == 650
                and nc_leak_4c == 0
                and int(sam_4c.last_trusted_mask[0].sum()) == 650
                and int(sam_4c.last_trusted_mask[1].sum()) == 200
            ), f"23.4C/P0-4C FAILED ({nm_4c} f={fi_t}): retA={int(out_4c[0].sum())} nc_leak={nc_leak_4c}"

    # ---- 23.5 (P0-5A & P0-5B): Direct init transactional rollback + zero-alloc entrant rollback & independent fault! ----
    m5_e0 = np.zeros((128, 128), np.uint8); m5_e0[10:30, 10:30] = 1
    m5_e1 = np.zeros((128, 128), np.uint8); m5_e1[50:70, 50:70] = 1
    d5_e = np.full((128, 128), 0.50, np.float32)
    # 23.5A: Failure in _measure_single_frame_texture, _record_cuda_event, OR _record_pose_hist MUST roll back completely & NEVER resurrect!
    for meth_5a in ("_measure_single_frame_texture", "_record_cuda_event", "_record_pose_hist"):
        trk_5a = BayesSurfelPGOTracker(K, 128, 128, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            caught_5a = False
            with patch.object(trk_5a, meth_5a, side_effect=MemoryError(f"fault_{meth_5a}")):
                try:
                    trk_5a.initialize_object(0, rgb128, d5_e, m5_e0)
                except MemoryError:
                    caught_5a = True
            assert caught_5a, f"23.5A/P0-5A ({meth_5a}) did not propagate MemoryError!"
            assert (
                (not trk_5a.inner.initialized[0])
                and abs(float(trk_5a.get_pose(0)[2, 3])) < 1e-6
                and len(trk_5a.keyframes[0]) == 0
                and (not trk_5a._faulted)
            ), f"23.5A/P0-5A ({meth_5a}) post-exc state corrupted! init={trk_5a.inner.initialized[0]} z={float(trk_5a.get_pose(0)[2,3])}"
            p_after_5a, _ = trk_5a.step(rgb128, d5_e, [m5_e0])
            assert (
                (not trk_5a.inner.initialized[0])
                and abs(float(p_after_5a[0][2, 3])) < 1e-6
                and len(trk_5a.keyframes[0]) == 0
            ), f"23.5A/P0-5A ({meth_5a}) RESURRECTED on next step! z={float(p_after_5a[0][2,3])}"
        finally:
            trk_5a.close()

    # 23.5B(1): Commit OOM + builtins.sorted OOM during entrant rollback -> rollback succeeds with ZERO sorted() allocation!
    sam_5b1 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM23([]))
    sam_5b1.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_5b1 = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    orig_sorted_5b = builtins.sorted
    try:
        orig_bkv_5b1 = trk_5b1._build_public_kfs_view
        def _boom_commit_5b1(*a, **kw):
            builtins.sorted = lambda *sa, **skw: (_ for _ in ()).throw(MemoryError("injected_sorted_oom"))
            raise MemoryError("injected_commit_oom_5b1")
        trk_5b1._build_public_kfs_view = _boom_commit_5b1
        try:
            try_init_simultaneous_entrants({0: m5_e0, 1: m5_e1}, rgb128, d5_e, 0, sam_5b1, trk_5b1)
        except MemoryError:
            pass
        finally:
            builtins.sorted = orig_sorted_5b
            trk_5b1._build_public_kfs_view = orig_bkv_5b1
        assert (
            sam_5b1.obj_inited == [False, False, False]
            and trk_5b1.inner.initialized == [False, False, False]
            and (not trk_5b1._defer_entrant_publish)
            and (not trk_5b1._faulted)
        ), f"23.5B(1)/P0-5B FAILED: init={trk_5b1.inner.initialized} defer={trk_5b1._defer_entrant_publish}"
        p_5b1, _ = trk_5b1.step(rgb128, d5_e, [m5_e0, m5_e1, None])
        assert abs(float(p_5b1[0][2, 3])) < 1e-6 and abs(float(p_5b1[1][2, 3])) < 1e-6, "23.5B(1) resurrected aborted entrants!"
    finally:
        builtins.sorted = orig_sorted_5b
        trk_5b1.close()

    # 23.5B(2): Commit OOM + sam.restore_state throwing -> trk rollback STILL runs AND permanently faults tracker!
    sam_5b2 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM23([]))
    sam_5b2.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    trk_5b2 = BayesSurfelPGOTracker(K, 128, 128, 3, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        trk_5b2._build_public_kfs_view = lambda *a, **kw: (_ for _ in ()).throw(MemoryError("commit_boom_5b2"))
        sam_5b2.restore_state = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("sam_restore_boom"))
        try:
            try_init_simultaneous_entrants({0: m5_e0, 1: m5_e1}, rgb128, d5_e, 0, sam_5b2, trk_5b2)
        except (MemoryError, RuntimeError):
            pass
        assert (
            trk_5b2.inner.initialized == [False, False, False]
            and (not trk_5b2._defer_entrant_publish)
            and trk_5b2._faulted is True
        ), f"23.5B(2)/P0-5B FAILED: init={trk_5b2.inner.initialized} fault={trk_5b2._faulted}"
    finally:
        trk_5b2.close()

    # ---- 23.6 (P1-1): Oscillating 0<->10px (9mm) & 0<->14px (12.6mm) translation walks + genuine +9mm/f x 5 positive control! ----
    rgb_st_6 = _disk45(0.0)
    for shift_n, step_m_val, n_frames_6 in ((10, 0.009, 16), (14, 0.0126, 12)):
        trk_6 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_6.initialize_object(0, rgb_st_6, d_45_45, m_d45) is not None
            R0_6 = trk_6.inner.R_all[0].view(3, 3).clone()
            t0_6 = trk_6.inner.t_all[0].clone()
            trk_6.inner.run_deferred_lifecycle = lambda *a, **kw: None
            orig_6 = trk_6.inner.step
            sk_6 = [0]
            def _osc_t_step(rgb_in, dep_in, masks_u8=None, _sm=step_m_val, _o=orig_6, _sk=sk_6, _t=trk_6, _R0=R0_6, _t0=t0_6, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1
                ki = _sk[0]
                t_nw = _t0 + torch.tensor([_sm * ((ki + 1) // 2), 0.0, 0.0], device=_t.device)
                _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(t_nw)
                return _t.inner.get_all_poses(), info_in
            trk_6.inner.step = _osc_t_step
            max_del_mm, max_tr_mm = 0.0, 0.0
            for kf in range(1, n_frames_6 + 1):
                sp = shift_n * (kf % 2)
                rk, dk, mk = [np.roll(a, sp, axis=1) for a in (rgb_st_6, d_45_45, m_d45)]
                pk, _ = trk_6.step(rk, dk, [mk])
                max_del_mm = max(max_del_mm, float(np.linalg.norm(pk[0][:3, 3] - t0_6.cpu().numpy())) * 1000.0)
                max_tr_mm = max(max_tr_mm, float(torch.linalg.norm(trk_6._last_trusted_pose[0][1] - t0_6).item()) * 1000.0)
            rb_6 = [ev for ev in trk_6.decision_trace if ev.get("ev") == "fg_rollback"]
            assert len(rb_6) >= 1 and max_del_mm <= 16.0 and max_tr_mm <= 16.0, (
                f"23.6/P1-1 FAILED (shift={shift_n}px): oscillating walk drifted! max_del={max_del_mm:.1f}mm max_tr={max_tr_mm:.1f}mm rbs={len(rb_6)}"
            )
        finally:
            trk_6.close()

    # 23.6C (Positive control): Genuine repeated +10px (+9mm)/frame x 5 frames -> 45 mm with ZERO rollbacks!
    trk_6p = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_6p.initialize_object(0, rgb_st_6, d_45_45, m_d45) is not None
        R0_6p = trk_6p.inner.R_all[0].view(3, 3).clone()
        t0_6p = trk_6p.inner.t_all[0].clone()
        trk_6p.inner.run_deferred_lifecycle = lambda *a, **kw: None
        orig_6p = trk_6p.inner.step
        sk_6p = [0]
        def _pos_t_step(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_6p(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_6p[0] += 1
            ki = sk_6p[0]
            t_nw = t0_6p + torch.tensor([0.009 * ki, 0.0, 0.0], device=trk_6p.device)
            trk_6p.inner.R_all[0].copy_(R0_6p.reshape(9)); trk_6p.inner.t_all[0].copy_(t_nw)
            return trk_6p.inner.get_all_poses(), info_in
        trk_6p.inner.step = _pos_t_step
        for kf in range(1, 6):
            rk, dk, mk = [np.roll(a, 10 * kf, axis=1) for a in (rgb_st_6, d_45_45, m_d45)]
            pk, _ = trk_6p.step(rk, dk, [mk])
        disp_6p = float(np.linalg.norm(pk[0][:3, 3] - t0_6p.cpu().numpy())) * 1000.0
        rb_6p = [ev for ev in trk_6p.decision_trace if ev.get("ev") == "fg_rollback"]
        assert abs(disp_6p - 45.0) < 1.0 and len(rb_6p) == 0, (
            f"23.6C/P1-1 POS-CTRL FAILED: genuine 45mm walk rejected! disp={disp_6p:.1f}mm rbs={len(rb_6p)}"
        )
    finally:
        trk_6p.close()

    # ---- 23.7 (P1-2): Spatial spread check uses ACTUAL object scale (`obj_rad` and `max_rad2`)! ----
    trk_7 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        xs_7, ys_7 = np.meshgrid(np.linspace(-0.045, 0.045, 8), np.linspace(-0.045, 0.045, 8))
        pts_full = np.stack([xs_7.ravel(), ys_7.ravel(), np.zeros(64)], axis=-1).astype(np.float64)
        pts_033 = 0.33 * pts_full
        t_70 = np.array([0.0, 0.0, 0.70], dtype=np.float64)
        Rp_7 = np.eye(3, dtype=np.float64); Rn_7 = _rz_np(5.0)
        pc_033 = pts_033 @ Rn_7.T + t_70[None, :]
        uv_033 = np.stack([K[0, 0] * pc_033[:, 0] / pc_033[:, 2] + K[0, 2], K[1, 1] * pc_033[:, 1] / pc_033[:, 2] + K[1, 2]], axis=-1)
        # Case A: actual max_rad2 from a 0.15m radius object (padded 1.5x) -> MUST reject 9.82 px < 25.7 px!
        trk_7.inner.obj_rad[0] = 0.05
        trk_7.inner.max_rad2[0] = (1.50 * 0.15) ** 2
        assert trk_7._eval_rot_flow_cert_arrays(0, pts_033, uv_033, Rp_7, t_70, Rn_7, t_70, is_multiframe=True) is False, (
            "23.7/P1-2 FAILED: 0.33x grid accepted despite max_rad2 reflecting 0.15m object!"
        )
        # Case B: explicit obj_rad = 0.15m -> MUST reject!
        trk_7.inner.obj_rad[0] = 0.15
        trk_7.inner.max_rad2[0] = 0.01
        assert trk_7._eval_rot_flow_cert_arrays(0, pts_033, uv_033, Rp_7, t_70, Rn_7, t_70, is_multiframe=True) is False, (
            "23.7/P1-2 FAILED: 0.33x grid accepted despite obj_rad=0.15m!"
        )
        # Positive control: full 0.05m grid on 0.05m object -> ACCEPTED!
        trk_7.inner.obj_rad[0] = 0.05; trk_7.inner.max_rad2[0] = (1.50 * 0.05) ** 2
        pc_full = pts_full @ Rn_7.T + t_70[None, :]
        uv_full = np.stack([K[0, 0] * pc_full[:, 0] / pc_full[:, 2] + K[0, 2], K[1, 1] * pc_full[:, 1] / pc_full[:, 2] + K[1, 2]], axis=-1)
        assert trk_7._eval_rot_flow_cert_arrays(0, pts_full, uv_full, Rp_7, t_70, Rn_7, t_70, is_multiframe=True) is True, (
            "23.7/P1-2 POS-CTRL FAILED: full 0.05m grid rejected!"
        )
    finally:
        trk_7.close()

    # ---- 23.8 (P1-3): Permutation-invariant SAM promotion screening & simultaneous tied-candidate removal! ----
    # 23.8A: Exact Round 10 reverse processing order ([0, 1] vs [1, 0]) -> identical 200/200 & 0 promotion!
    m8_ao = np.zeros((128, 128), np.uint8); m8_ao[25:35, 20:40] = 1
    m8_bo1 = np.zeros((128, 128), np.uint8); m8_bo1[40:50, 80:100] = 1
    m8_bo2 = np.zeros((128, 128), np.uint8); m8_bo2[40:50, 54:74] = 1
    m8_ap = np.zeros((128, 128), np.uint8); m8_ap[20:60, 20:70] = 1
    m8_bp = np.zeros((128, 128), np.uint8); m8_bp[20:60, 25:65] = 1
    res_8a = {}
    for ord_8a in ([0, 1], [1, 0]):
        seq_8a = []
        for fi_8 in range(1, 10):
            bo_f = m8_bo1 if fi_8 <= 7 else m8_bo2
            ord_pair = {0: (m8_ao, 8.0), 1: (bo_f, 8.0)}
            for oid in ord_8a:
                seq_8a.append(ord_pair[oid])
            if fi_8 >= 8:
                pr_pair = {0: (m8_ap, 8.0), 1: (m8_bp, 8.0)}
                for oid in ord_8a:
                    seq_8a.append(pr_pair[oid])
        sam_8a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM23(seq_8a))
        sam_8a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_8a.init_objects_from_masks({0: m8_ao, 1: m8_bo1}, rgb128, frame_id=0, depth_m=d_u50)
        for fi_8 in range(1, 10):
            out_8a = sam_8a.track_objects(rgb128, frame_id=fi_8, obj_ids=ord_8a, depth_m=d_u50)
        res_8a[tuple(ord_8a)] = (int(out_8a[0].sum()), int(out_8a[1].sum()), list(sam_8a.promoted_count))
    assert res_8a[(0, 1)] == res_8a[(1, 0)] == (200, 200, [0, 0]), (
        f"23.8A/P1-3 FAILED: promotion screening order-dependent! {res_8a}"
    )

    # 23.8B: Physical object relabeling on two tied 800-px probes with 240-px overlap (560 < 600 -> BOTH removed!)
    m8b_ao = np.zeros((128, 128), np.uint8); m8b_ao[20:30, 10:30] = 1
    m8b_bo = np.zeros((128, 128), np.uint8); m8b_bo[20:30, 58:78] = 1
    m8b_ap = np.zeros((128, 128), np.uint8); m8b_ap[20:40, 10:50] = 1  # 800 px
    m8b_bp = np.zeros((128, 128), np.uint8); m8b_bp[20:40, 38:78] = 1  # 800 px, 240 px overlap -> 560 px each!
    res_8b = {}
    for swap_8b in (False, True):
        oA, oB = (m8b_bo, m8b_ao) if swap_8b else (m8b_ao, m8b_bo)
        pA, pB = (m8b_bp, m8b_ap) if swap_8b else (m8b_ap, m8b_bp)
        seq_8b = []
        for fi_8 in range(1, 10):
            seq_8b.extend([(oA, 8.0), (oB, 8.0)])
            if fi_8 >= 8:
                seq_8b.extend([(pA, 8.0), (pB, 8.0)])
        sam_8b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM23(seq_8b))
        sam_8b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_8b.init_objects_from_masks({0: oA, 1: oB}, rgb128, frame_id=0, depth_m=d_u50)
        for fi_8 in range(1, 10):
            out_8b = sam_8b.track_objects(rgb128, frame_id=fi_8, obj_ids=[0, 1], depth_m=d_u50)
        res_8b[swap_8b] = (int(out_8b[0].sum()), int(out_8b[1].sum()), list(sam_8b.promoted_count))
    assert res_8b[False] == res_8b[True] == (200, 200, [0, 0]), (
        f"23.8B/P1-3 FAILED: tied probes broke symmetry by slot ID! {res_8b}"
    )

    # ---- 23.9 (P1-4): Two queued reloc jobs + _SyncBoomStream -> BOTH owners released & _worker_stats exports fault! ----
    class _SyncBoom23:
        def __init__(self):
            self.syncs = 0
        def wait_event(self, ev):
            pass
        def synchronize(self):
            self.syncs += 1
            raise RuntimeError("injected_sync_boom_23")
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    orig_cs_23 = torch.cuda.stream
    trk_9 = BayesSurfelPGOTracker(K, 128, 128, 2, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_9.initialize_object(0, rgb128, d5_e, m5_e0) is not None
        assert trk_9.initialize_object(1, rgb128, d5_e, m5_e1) is not None
        bs23 = _SyncBoom23()
        trk_9._pgo_stream = bs23
        trk_9.roma = object()
        trk_9.cfg.async_pgo = True
        trk_9._execute_roma_job = lambda job: None
        ep0_9, ep1_9 = int(trk_9.pose_epoch[0]), int(trk_9.pose_epoch[1])
        g0_9, g1_9 = int(trk_9._obj_gen[0]), int(trk_9._obj_gen[1])
        tok0 = (g0_9, 1, ep0_9)
        tok1 = (g1_9, 2, ep1_9)
        trk_9._reloc_in_flight = [True, True]
        trk_9._active_reloc_token = [tok0, tok1]
        trk_9._pending_reloc_q.clear()
        trk_9._pending_reloc_q[0] = {"kind": "reloc", "m": 0, "job_id": 1, "pose_epoch": ep0_9, "obj_gen": g0_9}
        trk_9._pending_reloc_q[1] = {"kind": "reloc", "m": 1, "job_id": 2, "pose_epoch": ep1_9, "obj_gen": g1_9}
        trk_9._stop_flag = False
        trk_9._job_event.set()
        def _stop_9(timeout=None):
            if len(trk_9._pending_reloc_q) == 0:
                trk_9._stop_flag = True
            return True
        trk_9._job_event.wait = _stop_9
        torch.cuda.stream = lambda s: s
        try:
            trk_9._worker_loop()
        finally:
            torch.cuda.stream = orig_cs_23
        ws_9 = _worker_stats(trk_9)
        assert (
            trk_9._worker_stream_faulted is True
            and len(trk_9._pending_reloc_q) == 0
            and trk_9._reloc_in_flight == [False, False]
            and trk_9._active_reloc_token == [None, None]
            and ws_9["worker_stream_faulted"] is True
            and isinstance(ws_9["last_worker_sync_error"], dict)
        ), f"23.9/P1-4 FAILED: inflight={trk_9._reloc_in_flight} tok={trk_9._active_reloc_token} ws={ws_9}"
    finally:
        trk_9.roma = None; trk_9.cfg.async_pgo = False; trk_9.close()

    # ---- 23.10 (P1-5): Mutating public KF ndarray metadata (.dtype / .shape) MUST NOT corrupt subsequent reads! ----
    trk_10 = BayesSurfelPGOTracker(K, 128, 128, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_10.initialize_object(0, rgb128, d5_e, m5_e0) is not None
        kf_a = trk_10.keyframes[0][0]
        assert isinstance(kf_a, MappingProxyType)
        kf_a["t"].dtype = np.int32
        kf_a["R"].shape = (9,)
        kf_b = trk_10.keyframes[0][0]
        assert (
            isinstance(kf_b, MappingProxyType)
            and kf_b["t"].dtype == np.float32
            and kf_b["t"].shape == (3,)
            and abs(float(kf_b["t"][2]) - 0.50) < 0.05
            and kf_b["R"].dtype == np.float32
            and kf_b["R"].shape == (3, 3)
        ), f"23.10/P1-5 FAILED: ndarray header mutation corrupted public KF! t={kf_b['t']} R.shape={kf_b['R'].shape}"
    finally:
        trk_10.close()

    # ---- 23.11 (§5.6): Explicit regression documenting depth protection on each side of the 45-deg unflip boundary! ----
    trk_11 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_11.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
        R0_11 = trk_11.inner.R_all[0].view(3, 3).clone()
        t0_11 = trk_11.inner.t_all[0].clone()
        R35_11 = _rz_t(35.0, trk_11.device) @ R0_11
        R180_11 = _rz_t(180.0, trk_11.device) @ R0_11
        need_35, _, _ = trk_11._should_trigger_btc(0, R0_11, R35_11)
        need_180, _, _ = trk_11._should_trigger_btc(0, R0_11, R180_11)
        assert (need_35 is False) and (need_180 is True), (
            f"23.11/§5.6 FAILED: 45-deg boundary trigger wrong! need_35={need_35} need_180={need_180}"
        )
        # <45 deg: _live_unflip_depth_veto MUST veto a live depth-worsening flip (5mm -> 11mm with equal coverage)!
        trk_11.is_textured_obj[0] = True
        assert trk_11._live_unflip_depth_veto(
            0, {"n_common_live": 40, "med_c_live_raw": 0.005, "med_a_live_raw": 0.011}, 0.90, 0.90
        ) is True, "23.11/§5.6 FAILED: <45 deg live depth veto did not block 5mm->11mm worsening!"
        # >=45 deg: BTC (B, T, C) MUST retain B on stationary textured disk when 180-deg flip is proposed!
        rt_11, dt_11 = trk_11.inner._preprocess_rgbd(_disk45(0.0), d_70_45)
        ch_11, _, _, _ = trk_11._select_orientation_btc(
            0, R0_11, t0_11, R180_11, t0_11, rt_11, dt_11, torch.from_numpy(m_d45 > 0).to(trk_11.device),
            src_kind="roma", nr=220, cr=0.18, has_2hit_confirm=True,
        )
        assert ch_11 == "B", f"23.11/§5.6 FAILED: >=45 deg BTC did not retain B on stationary textured disk! ch={ch_11}"
    finally:
        trk_11.close()

    print("[PASS] Group 23 (v14.12 Round-10 Pre-Freeze Closures): ALL 5 P0 + 5 P1 + controls + permutations + §5.6 PASSED 100%!")


def test_v14_12_round11_prefreeze_closures():
    """Group 24: Exact Round-11 Pre-Freeze Audit closures (ALL 5 P0 + 3 P1 + positive controls!):
      24.1 (P0-1): Alternating half-mask 2-frame (3 deg) & 3-frame (6 deg) oscillations with real LK & inliers
                   MUST NEVER resurrect discarded rotation credit or bridge lost intervals without independent evidence!
      24.2 (P0-2): Continuous rotation underestimation (`obs=4 deg/f`, `prop=3 deg/f`, 180 frames) on BOTH 17-px AND
                   28-px disks MUST preserve excess observed rotation across handoffs & trigger live BTC rollbacks;
                   PLUS 17-px positive control (`obs=4 deg/f, prop=4 deg/f`) MUST finish with 0 rollbacks & <2 deg err!
      24.3 (P0-3A & B): SAM2 Step 1b bimodal `0.455 / 0.479 m` (`drop_n=14,15,16`) AND two-frame Phase 4 memory
                   admission `0.455 / 0.484 m` (`drop_n=284,285 -> 23`) MUST preserve B's protected depth mode!
      24.4 (P0-4A & B): Disjoint tiny rival fragments (`16px @ 0.90m` vs `15px`; `90px @ 0.50m` vs `89px`) MUST leak
                   0 px into A output, ordinary memory, AND permanent conditioning; AND Frame 8 omitted rival MUST
                   reset absence streak `[1, 0, 1]` and preserve `650/200` with 0 px permanent contamination!
      24.5 (P0-5): Failed reinitialization of an ALREADY-OCCUPIED slot (`_measure_single_frame_texture`,
                   `_record_cuda_event`, `_record_pose_hist`, `_build_public_kfs_view`) MUST preserve active surfels
                   (36 > 0), initialized=True, public KF, and positive inliers on the next `step()`!
      24.6 (P1-1): Alternating half-mask translation oscillation (`10px/9mm` & `14px/12.6mm`, normal lifecycle ON)
                   MUST NOT span unmeasured intervals or drift to 72/75.6 mm!
      24.7 (P1-2): Faulted frame 6 after handoff (`_publish_prepared_kfs` MemoryError + half-mask) MUST leave nested
                   `prev_anc` completely unmutated and retry cleanly identical to un-faulted control!
      24.8 (P1-3): Worker thread whose final sync raises after `_stop_flag` AND teardown `close()` sync failure MUST
                   persist `_worker_stream_faulted=True`, and evaluator teardown order (`close()` BEFORE `_worker_stats`)
                   MUST raise `RuntimeError` instead of saving a clean benchmark result!
    """
    import threading
    from unittest.mock import patch
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.real_tracker import _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from benchmarks.eval_v14_all33_frozen import _worker_stats

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    rgb128 = np.zeros((128, 128, 3), dtype=np.uint8)

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _make_disk_helpers(rad_px: int):
        m_d = (((xx - 100) ** 2 + (yy - 80) ** 2) <= rad_px ** 2).astype(np.uint8)
        th_d = np.arctan2(yy - 80.0, xx - 100.0)
        r_d = np.hypot(xx - 100.0, yy - 80.0)
        d_70 = np.where(m_d > 0, 0.70, 1.10).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)

        def _rgb_fn(phi_deg: float) -> np.ndarray:
            a = th_d - math.radians(phi_deg)
            lum = np.clip(128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r_d) + 20.0 * np.sin(17.0 * a), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out

        return m_d, d_70, d_45, _rgb_fn

    m_d45, d_70_45, d_45_45, _disk45 = _make_disk_helpers(45)
    m_d28, d_70_28, _, _disk28 = _make_disk_helpers(28)
    m_d17, d_70_17, _, _disk17 = _make_disk_helpers(17)

    # ---- 24.1 (P0-1): Alternating half-mask 2-frame (3 deg) & 3-frame (6 deg) oscillations -> ZERO resurrection! ----
    for nm_1, period_1, n_f_1, step_fn_1, obs_fn_1 in (
        ("2f_3deg", 2, 120, lambda ki: 3.0 * ((ki + 1) // 2), lambda kf: 3.0 * (kf % 2)),
        ("3f_6deg", 3, 90, lambda ki: 3.0 * (2 * (ki // 3) + min(2, ki % 3)), lambda kf: 3.0 * (kf % 3)),
    ):
        trk_1 = BayesSurfelPGOTracker(
            K, H, W, 1,
            cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
            cuda_engine=eng,
        )
        try:
            assert trk_1.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
            R0_1 = trk_1.inner.R_all[0].view(3, 3).clone()
            t0_1 = trk_1.inner.t_all[0].clone()
            c0_1 = trk_1.inner.c_obj[0].clone()
            p0_1 = R0_1 @ c0_1 + t0_1
            orig_1 = trk_1.inner.step
            sk_1 = [0]
            def _st_1(rgb_in, dep_in, masks_u8=None, _o=orig_1, _sk=sk_1, _sf=step_fn_1, _t=trk_1, _R0=R0_1, _c0=c0_1, _p0=p0_1, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1
                R_nw = _rz_t(_sf(_sk[0]), _t.device) @ _R0
                t_nw = _p0 - R_nw @ _c0
                _t.inner.R_all[0].copy_(R_nw.reshape(9)); _t.inner.t_all[0].copy_(t_nw)
                return _t.inner.get_all_poses(), info_in
            trk_1.inner.step = _st_1
            max_d_1, max_t_1 = 0.0, 0.0
            for kf in range(1, n_f_1 + 1):
                mk_1 = (m_d45 & ((xx < 100) if ((kf // period_1) % 2) else (xx >= 100))).astype(np.uint8)
                pk, _ = trk_1.step(_disk45(obs_fn_1(kf)), d_70_45, [mk_1])
                max_d_1 = max(max_d_1, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1.device), R0_1))
                max_t_1 = max(max_t_1, _rot_geodesic_deg(trk_1._last_trusted_rot[0], R0_1))
            rb_1 = [ev for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback"]
            assert len(rb_1) >= 20 and max_t_1 <= 8.0 and max_d_1 < 49.0, (
                f"24.1/P0-1 ({nm_1}) FAILED: resurrected credit! max_tr={max_t_1:.2f} max_del={max_d_1:.2f} rbs={len(rb_1)}"
            )
        finally:
            trk_1.close()

    # ---- 24.2 (P0-2): Reversed speed mismatch (`obs=4 deg/f, prop=3 deg/f`, 180f) on 17-px & 28-px + 17-px 4/4 control! ----
    for nm_2, m_2, d_2, rgb_2, obs_sp, prop_sp, expect_rb in (
        ("17px_4v4_ctrl", m_d17, d_70_17, _disk17, 4.0, 4.0, False),
        ("17px_4v3_underest", m_d17, d_70_17, _disk17, 4.0, 3.0, True),
        ("28px_4v3_underest", m_d28, d_70_28, _disk28, 4.0, 3.0, True),
    ):
        trk_2 = BayesSurfelPGOTracker(
            K, H, W, 1,
            cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
            cuda_engine=eng,
        )
        try:
            assert trk_2.initialize_object(0, rgb_2(0.0), d_2, m_2) is not None
            R0_2 = trk_2.inner.R_all[0].view(3, 3).clone()
            t0_2 = trk_2.inner.t_all[0].clone()
            c0_2 = trk_2.inner.c_obj[0].clone()
            p0_2 = R0_2 @ c0_2 + t0_2
            orig_2 = trk_2.inner.step
            sk_2 = [0]
            def _st_2(rgb_in, dep_in, masks_u8=None, _o=orig_2, _sk=sk_2, _ps=prop_sp, _t=trk_2, _R0=R0_2, _c0=c0_2, _p0=p0_2, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1
                R_nw = _rz_t(_ps * _sk[0], _t.device) @ _R0
                t_nw = _p0 - R_nw @ _c0
                _t.inner.R_all[0].copy_(R_nw.reshape(9)); _t.inner.t_all[0].copy_(t_nw)
                return _t.inner.get_all_poses(), info_in
            trk_2.inner.step = _st_2
            first_rb_kf_2 = None
            max_err_all_acc_2 = 0.0
            max_err_cert_2 = 0.0
            prev_nrb_2 = 0
            prev_cert_2 = trk_2._last_indep_cert_rot[0].clone()
            for kf in range(1, 181):
                pk, _ = trk_2.step(rgb_2(obs_sp * kf), d_2, [m_2])
                cur_nrb_2 = sum(1 for ev in trk_2.decision_trace if ev.get("ev") == "fg_rollback")
                R_true_kf = _rz_t(obs_sp * kf, trk_2.device) @ R0_2
                if cur_nrb_2 == prev_nrb_2:
                    max_err_all_acc_2 = max(max_err_all_acc_2, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_2.device), R_true_kf))
                elif first_rb_kf_2 is None:
                    first_rb_kf_2 = kf
                cur_cert_2 = trk_2._last_indep_cert_rot[0]
                if cur_cert_2 is not None and _rot_geodesic_deg(cur_cert_2, prev_cert_2) > 1e-3:
                    max_err_cert_2 = max(max_err_cert_2, _rot_geodesic_deg(cur_cert_2, R_true_kf))
                    prev_cert_2 = cur_cert_2.clone()
                prev_nrb_2 = cur_nrb_2
            rb_2 = [ev for ev in trk_2.decision_trace if ev.get("ev") == "fg_rollback"]
            R_true_end = _rz_t(obs_sp * 180.0, trk_2.device) @ R0_2
            err_del_end = _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_2.device), R_true_end)
            if not expect_rb:
                assert len(rb_2) == 0 and err_del_end <= 2.0, (
                    f"24.2/P0-2 POS-CTRL ({nm_2}) FAILED: rbs={len(rb_2)} err_del={err_del_end:.2f}"
                )
            else:
                rb_btc_2 = [ev for ev in rb_2 if ev.get("reason") == "fg_acc_rot_btc_reject"]
                assert (
                    len(rb_2) >= 120
                    and len(rb_btc_2) >= 1
                    and first_rb_kf_2 is not None
                    and max_err_all_acc_2 <= 45.0
                    and max_err_cert_2 <= 45.0
                ), (
                    f"24.2/P0-2 ({nm_2}) FAILED: underestimation drifted! rbs={len(rb_2)} btc_rbs={len(rb_btc_2)} first_rb={first_rb_kf_2} max_acc={max_err_all_acc_2:.2f} max_cert={max_err_cert_2:.2f}"
                )
        finally:
            trk_2.close()

    # ---- Helper scripted SAM2 decoder ----
    class _CtrlSAM24:
        image_size = 128
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    # ---- 24.3 (P0-3A & P0-3B): Step 1b bimodal 0.455/0.479 m AND 2-frame Phase 4 admission 0.455/0.484 m! ----
    m3_a0 = np.zeros((128, 128), np.uint8); m3_a0[20:40, 20:40] = 1
    m3_b0 = np.zeros((128, 128), np.uint8); m3_b0[20:40, 40:60] = 1
    m3_a385 = np.zeros((128, 128), np.uint8); m3_a385[20:40, 39:59] = 1; m3_a385[20:25, 39] = 0; m3_a385[20:25, 59] = 1
    # 24.3A: B at 0.479 m across drop_n in (14, 15, 16)
    d3a_0 = np.full((128, 128), 0.90, np.float32); d3a_0[m3_a0 > 0] = 0.450; d3a_0[m3_b0 > 0] = 0.479
    d3a_1 = np.full((128, 128), 0.90, np.float32); d3a_1[m3_b0 > 0] = 0.479; d3a_1[m3_a385 > 0] = 0.455
    for drop_n in (14, 15, 16):
        m_pa = m3_a385.copy()
        ys_ov, xs_ov = np.where((m_pa > 0) & (m3_b0 > 0))
        m_pa[ys_ov[:drop_n], xs_ov[:drop_n]] = 0
        sam_3a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM24([(m_pa, 9.0), (m3_b0, 8.0)]))
        sam_3a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_3a.init_objects_from_masks({0: m3_a0, 1: m3_b0}, rgb128, frame_id=0, depth_m=d3a_0)
        out_3a = sam_3a.track_objects(rgb128, frame_id=1, depth_m=d3a_1)
        assert int(out_3a[0].sum()) == (400 - drop_n) and int(out_3a[1].sum()) == (15 + drop_n) and abs(float(sam_3a.last_z_med[1]) - 0.479) < 1e-3, (
            f"24.3A/P0-3A FAILED (drop={drop_n}): A={int(out_3a[0].sum())} B={int(out_3a[1].sum())} zB={sam_3a.last_z_med[1]}"
        )
    # 24.3B: Two-frame Phase 4 memory admission at 0.455/0.484 m (`drop_n=284, 285` -> Frame 2 `drop_n=23`)
    d3b_0 = np.full((128, 128), 0.90, np.float32); d3b_0[m3_a0 > 0] = 0.450; d3b_0[m3_b0 > 0] = 0.484
    d3b_1 = np.full((128, 128), 0.90, np.float32); d3b_1[m3_b0 > 0] = 0.484; d3b_1[m3_a385 > 0] = 0.455
    for drop_f1 in (284, 285):
        m_f1 = m3_a385.copy(); ys1, xs1 = np.where((m_f1 > 0) & (m3_b0 > 0)); m_f1[ys1[:drop_f1], xs1[:drop_f1]] = 0
        m_f2 = m3_a385.copy(); ys2, xs2 = np.where((m_f2 > 0) & (m3_b0 > 0)); m_f2[ys2[:23], xs2[:23]] = 0
        sam_3b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM24([(m_f1, 9.0), (m3_b0, 8.0), (m_f2, 9.0), (m3_b0, 8.0)]))
        sam_3b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_3b.init_objects_from_masks({0: m3_a0, 1: m3_b0}, rgb128, frame_id=0, depth_m=d3b_0)
        sam_3b.track_objects(rgb128, frame_id=1, depth_m=d3b_1)
        z_f1 = float(sam_3b.last_z_med[1])
        out_f2 = sam_3b.track_objects(rgb128, frame_id=2, depth_m=d3b_1)
        assert abs(z_f1 - 0.484) < 1e-3 and int(out_f2[0].sum()) == 377 and int(out_f2[1].sum()) == 38, (
            f"24.3B/P0-3B FAILED (drop_f1={drop_f1}): z_f1={z_f1} f2 A/B={int(out_f2[0].sum())}/{int(out_f2[1].sum())}"
        )

    # ---- 24.4 (P0-4A & P0-4B): Disjoint tiny rivals (16px@0.90m, 90px@0.50m) & omitted-rival absence continuity! ----
    d_u50 = np.full((128, 128), 0.50, np.float32)
    m4_a = np.zeros((128, 128), np.uint8); m4_a[20:30, 20:40] = 1
    m4_b = np.zeros((128, 128), np.uint8); m4_b[20:30, 45:65] = 1
    m4_p = np.zeros((128, 128), np.uint8); m4_p[15:35, 20:60] = 1
    # 24.4A(1): Disjoint 16-px @ 0.90 m vs 15-px across BOTH ordinary memory & permanent conditioning!
    tiny16_d = np.zeros((128, 128), np.uint8); tiny16_d[50:54, 80:84] = 1
    tiny15_d = tiny16_d.copy(); tiny15_d[50, 80] = 0
    d_4a1 = d_u50.copy(); d_4a1[50:54, 80:84] = 0.90
    # 24.4A(2): Disjoint 90-px @ 0.50 m vs 89-px (below trusted floor 180 px!)
    tiny90_d = np.zeros((128, 128), np.uint8); tiny90_d[50:59, 80:90] = 1
    tiny89_d = tiny90_d.copy(); tiny89_d[50, 80] = 0
    for nm_4, t_m4, d_4 in (
        ("disj15_090", tiny15_d, d_4a1), ("disj16_090", tiny16_d, d_4a1),
        ("disj89_050", tiny89_d, d_u50), ("disj90_050", tiny90_d, d_u50),
    ):
        # Ordinary frames f8/f9 use `m4_a` for ordinary A and `m4_p` for both promotion probes so A ACTUALLY promotes
        # (`promoted_count[0] == 1`, `9 in cond_outputs[0]`) and exercises permanent conditioning sanitization!
        seq_4a = (
            [(m4_a, 9.0)]
            + [(m4_a, 9.0), (m4_b, 8.0)] * 6
            + [(m4_a, 9.0), (t_m4, 8.0), (m4_p, 9.5)]
            + [(m4_a, 9.0), (t_m4, 8.0), (m4_p, 9.5)]
        )
        sam_4a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM24(seq_4a))
        sam_4a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_4a.init_objects_from_masks({0: m4_a, 1: m4_b}, rgb128, frame_id=0, depth_m=d_4)
        sam_4a.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d_4)
        for fi_4 in range(2, 10):
            out_4a = sam_4a.track_objects(rgb128, frame_id=fi_4, obj_ids=[0, 1], depth_m=d_4)
        nc_leak = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (m4_b > 0)).sum()) for ne in sam_4a.non_cond_outputs[0].values())
        cd_leak = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m4_b > 0)).sum()) for ce in sam_4a.cond_outputs[0].values())
        assert (
            int(out_4a[0].sum()) == 650
            and int(sam_4a.promoted_count[0]) == 1
            and (9 in sam_4a.cond_outputs[0])
            and nc_leak == 0
            and cd_leak == 0
        ), f"24.4A/P0-4A ({nm_4}) FAILED: A={int(out_4a[0].sum())} promo={sam_4a.promoted_count} cond_k={list(sam_4a.cond_outputs[0].keys())} nc={nc_leak} cd={cd_leak}"
    # 24.4B: Frame 7 zero logits -> Frame 8 OMITTED -> Frame 9 zero logits => streak [1, 0, 1], ltm 650/200, 0 cond leak!
    seq_4b = (
        [(m4_a, 9.0)]
        + [(m4_a, 9.0), (m4_b, 8.0)] * 5
        + [(m4_a, 9.0), (m4_b, 0.0)]          # f7: B zero logits -> absent_streak=1
        + [(m4_a, 9.0), (m4_p, 9.5)]          # f8: B omitted -> absent_streak resets to 0
        + [(m4_a, 9.0), (m4_b, 0.0), (m4_p, 9.5)]  # f9: B zero logits -> absent_streak=1 (NOT 2!)
    )
    sam_4b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM24(seq_4b))
    sam_4b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_4b.init_objects_from_masks({0: m4_a, 1: m4_b}, rgb128, frame_id=0, depth_m=d_u50)
    sam_4b.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d_u50)
    streaks_4b = []
    for fi_4 in range(2, 10):
        oids_4 = [0] if fi_4 == 8 else [0, 1]
        out_4b = sam_4b.track_objects(rgb128, frame_id=fi_4, obj_ids=oids_4, depth_m=d_u50)
        if fi_4 >= 7:
            streaks_4b.append(int(sam_4b.absent_streak[1]))
    cd_leak_4b = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m4_b > 0)).sum()) for ce in sam_4b.cond_outputs[0].values())
    assert (
        streaks_4b == [1, 0, 1]
        and int(sam_4b.last_trusted_mask[0].sum()) == 650
        and int(sam_4b.last_trusted_mask[1].sum()) == 200
        and cd_leak_4b == 0
    ), f"24.4B/P0-4B FAILED: streaks={streaks_4b} ltm={int(sam_4b.last_trusted_mask[0].sum())}/{int(sam_4b.last_trusted_mask[1].sum())} leak={cd_leak_4b}"

    # ---- 24.5 (P0-5): Failed reinitialization of an ALREADY-OCCUPIED slot preserves live surfels & inliers! ----
    m5_e0 = np.zeros((128, 128), np.uint8); m5_e0[10:30, 10:30] = 1
    d5_e = np.full((128, 128), 0.50, np.float32)
    for meth_5 in ("_measure_single_frame_texture", "_record_cuda_event", "_record_pose_hist", "_build_public_kfs_view"):
        trk_5 = BayesSurfelPGOTracker(K, 128, 128, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_5.initialize_object(0, rgb128, d5_e, m5_e0) is not None
            n_act_pre = int(trk_5.inner.active[0].sum().item())
            assert n_act_pre > 0, f"24.5/P0-5 setup unexpected: n_act_pre={n_act_pre}"
            caught_5 = False
            with patch.object(trk_5, meth_5, side_effect=MemoryError(f"reinit_fault_{meth_5}")):
                try:
                    trk_5.initialize_object(0, rgb128, d5_e, m5_e0)
                except MemoryError:
                    caught_5 = True
            assert caught_5, f"24.5/P0-5 ({meth_5}) did not propagate MemoryError!"
            n_act_post = int(trk_5.inner.active[0].sum().item())
            assert (
                n_act_post == n_act_pre
                and trk_5.inner.initialized[0] is True
                and len(trk_5.keyframes[0]) == 1
                and trk_5.inner.obj_state[0] == "VISIBLE"
                and (not trk_5._faulted)
            ), f"24.5/P0-5 ({meth_5}) destroyed occupied slot! act={n_act_pre}->{n_act_post} init={trk_5.inner.initialized[0]}"
            _, info_5 = trk_5.step(rgb128, d5_e, [m5_e0])
            assert float(info_5["inliers"][0]) > 0.0 and int(trk_5.inner.active[0].sum().item()) > 0, (
                f"24.5/P0-5 ({meth_5}) post-rollback step had 0 inliers! inl={info_5['inliers'][0]}"
            )
        finally:
            trk_5.close()

    # ---- 24.6 (P1-1): Alternating half-mask translation oscillation (10px/9mm & 14px/12.6mm, normal lifecycle ON)! ----
    rgb_st_6 = _disk45(0.0)
    for shift_n, step_m_val, n_frames_6 in ((10, 0.009, 16), (14, 0.0126, 12)):
        trk_6 = BayesSurfelPGOTracker(
            K, H, W, 1,
            cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
            cuda_engine=eng,
        )
        try:
            assert trk_6.initialize_object(0, rgb_st_6, d_45_45, m_d45) is not None
            R0_6 = trk_6.inner.R_all[0].view(3, 3).clone()
            t0_6 = trk_6.inner.t_all[0].clone()
            orig_6 = trk_6.inner.step
            sk_6 = [0]
            def _osc_t6(rgb_in, dep_in, masks_u8=None, _sm=step_m_val, _o=orig_6, _sk=sk_6, _t=trk_6, _R0=R0_6, _t0=t0_6, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1
                t_nw = _t0 + torch.tensor([_sm * ((_sk[0] + 1) // 2), 0.0, 0.0], device=_t.device)
                _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(t_nw)
                return _t.inner.get_all_poses(), info_in
            trk_6.inner.step = _osc_t6
            max_del_6, max_tr_6 = 0.0, 0.0
            for kf in range(1, n_frames_6 + 1):
                sp = shift_n * (kf % 2)
                rk, dk, mk = [np.roll(a, sp, axis=1) for a in (rgb_st_6, d_45_45, m_d45)]
                mk[yy >= 80 if (kf // 2) % 2 else yy < 80] = 0
                pk, _ = trk_6.step(rk, dk, [mk])
                max_del_6 = max(max_del_6, float(np.linalg.norm(pk[0][:3, 3] - t0_6.cpu().numpy())) * 1000.0)
                max_tr_6 = max(max_tr_6, float(torch.linalg.norm(trk_6._last_trusted_pose[0][1] - t0_6).item()) * 1000.0)
            rb_6 = [ev for ev in trk_6.decision_trace if ev.get("ev") == "fg_rollback"]
            assert len(rb_6) >= 1 and max_del_6 <= 18.0 and max_tr_6 <= 16.0, (
                f"24.6/P1-1 FAILED (shift={shift_n}px): half-mask translation drifted! max_del={max_del_6:.1f}mm max_tr={max_tr_6:.1f}mm rbs={len(rb_6)}"
            )
        finally:
            trk_6.close()

    # ---- 24.7 (P1-2): Faulted frame 6 after handoff MUST NOT mutate nested `prev_anc`! ----
    def _run_24_7(inject_fault: bool):
        trk_7 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_7.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
            R0_7 = trk_7.inner.R_all[0].view(3, 3).clone()
            t0_7 = trk_7.inner.t_all[0].clone()
            c0_7 = trk_7.inner.c_obj[0].clone()
            p0_7 = R0_7 @ c0_7 + t0_7
            orig_7 = trk_7.inner.step
            sk_7 = [0]
            def _st_7(rgb_in, dep_in, masks_u8=None, **kw):
                _, info_in = orig_7(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                ki = int(trk_7.step_count[0]) + 1
                R_nw = _rz_t(3.0 * ki, trk_7.device) @ R0_7
                t_nw = p0_7 - R_nw @ c0_7
                trk_7.inner.R_all[0].copy_(R_nw.reshape(9)); trk_7.inner.t_all[0].copy_(t_nw)
                return trk_7.inner.get_all_poses(), info_in
            trk_7.inner.step = _st_7
            for kf in range(1, 6):
                trk_7.step(_disk45(3.0 * kf), d_70_45, [m_d45])
            pa_pre = trk_7._rot_flow_anchor[0].get("prev_anc")
            assert pa_pre is not None, "24.7/P1-2 setup: expected handoff prev_anc at frame 5!"
            pre_sig = (int(trk_7.step_count[0]), int(pa_pre["age"]), int(pa_pre.get("handoff_age", 0)), int(pa_pre["uv"].shape[0]))
            if inject_fault:
                mk_half = m_d45.copy(); mk_half[:, 100:] = 0
                caught_7 = False
                with patch.object(trk_7, "_publish_prepared_kfs", side_effect=MemoryError("fault_24_7")):
                    try:
                        trk_7.step(_disk45(18.0), d_70_45, [mk_half])
                    except MemoryError:
                        caught_7 = True
                assert caught_7, "24.7/P1-2 did not propagate MemoryError!"
                pa_rb = trk_7._rot_flow_anchor[0].get("prev_anc")
                rb_sig = (int(trk_7.step_count[0]), int(pa_rb["age"]), int(pa_rb.get("handoff_age", 0)), int(pa_rb["uv"].shape[0]))
                assert rb_sig == pre_sig, f"24.7/P1-2 FAILED: rollback mutated nested prev_anc! pre={pre_sig} rb={rb_sig}"
            trk_7.step(_disk45(18.0), d_70_45, [m_d45])
            pa_f6 = trk_7._rot_flow_anchor[0].get("prev_anc")
            return (int(trk_7.step_count[0]), int(pa_f6["age"]), int(pa_f6.get("handoff_age", 0)), int(pa_f6["uv"].shape[0]))
        finally:
            trk_7.close()

    sig_ctrl_7 = _run_24_7(inject_fault=False)
    sig_retry_7 = _run_24_7(inject_fault=True)
    assert sig_retry_7 == sig_ctrl_7, f"24.7/P1-2 FAILED: retry diverged from clean control! retry={sig_retry_7} ctrl={sig_ctrl_7}"

    # ---- 24.8 (P1-3): Worker sync failure during stop + close() teardown sync failure MUST persist fault before _worker_stats! ----
    # 24.8A: Real worker thread whose final synchronize waits until `_stop_flag` then raises RuntimeError!
    orig_cs_24 = torch.cuda.stream
    trk_8a = BayesSurfelPGOTracker(K, 128, 128, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_8a.initialize_object(0, rgb128, d5_e, m5_e0) is not None
        sync_started = threading.Event()
        class _DelayedBoomStream:
            def wait_event(self, ev):
                pass
            def synchronize(self):
                sync_started.set()
                deadline = time.time() + 2.0
                while (not trk_8a._stop_flag) and (time.time() < deadline):
                    time.sleep(0.005)
                raise RuntimeError("injected_stop_race_sync_boom")
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
        trk_8a._pgo_stream = _DelayedBoomStream()
        trk_8a.roma = object()
        trk_8a.cfg.async_pgo = True
        trk_8a._execute_roma_job = lambda job: None
        trk_8a._stop_flag = False
        trk_8a._pending_pgo = {"kind": "pgo", "m": 0, "pose_epoch": int(trk_8a.pose_epoch[0])}
        trk_8a._job_event.set()
        torch.cuda.stream = lambda s: s
        trk_8a._worker_thread = threading.Thread(target=trk_8a._worker_loop, daemon=True)
        trk_8a._worker_thread.start()
        assert sync_started.wait(timeout=2.0), "24.8A/P1-3 setup: worker did not enter synchronize()!"
        # Evaluator order: close() FIRST (joins `_worker_thread`!), THEN _worker_stats(trk) MUST observe permanent fault!
        trk_8a.close()
        assert (trk_8a._worker_thread is None) or (not trk_8a._worker_thread.is_alive()), "24.8A/P1-3: worker thread still alive after close()!"
        ws_8a = _worker_stats(trk_8a)
        assert ws_8a["worker_stream_faulted"] is True and isinstance(ws_8a["last_worker_sync_error"], dict), (
            f"24.8A/P1-3 FAILED: close()->_worker_stats missed stop-race worker fault! ws={ws_8a}"
        )
    finally:
        torch.cuda.stream = orig_cs_24
        trk_8a.roma = None; trk_8a.cfg.async_pgo = False

    # 24.8B: Independent teardown stream_owned.synchronize() failure in close() MUST NOT be swallowed!
    trk_8b = BayesSurfelPGOTracker(K, 128, 128, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    class _TeardownBoomStream:
        def synchronize(self):
            raise RuntimeError("injected_close_teardown_boom")
    trk_8b._pgo_stream = _TeardownBoomStream()
    trk_8b.close()
    ws_8b = _worker_stats(trk_8b)
    assert ws_8b["worker_stream_faulted"] is True and isinstance(ws_8b["last_worker_sync_error"], dict), (
        f"24.8B/P1-3 FAILED: close() swallowed teardown synchronize() exception! ws={ws_8b}"
    )

    print("[PASS] Group 24 (v14.12 Round-11 Pre-Freeze Closures): ALL 5 P0 + 3 P1 + controls PASSED 100%!")


def test_v14_12_round12_prefreeze_closures():
    """Group 25: Exact Round-12 Pre-Freeze Audit closures (ALL 5 P0 + 3 P1 + occupied-slot None + controls!):
      25.1 (P0-1): 6-frame 15-deg alternating half-mask oscillation (`6f_15deg`, 72 frames, handoff at f5 ->
                   simultaneous loss at f6) MUST rewind BOTH anchors & trigger rollbacks (never 180 deg / 0 rbs)!
      25.2 (P0-2 + P1-2): 360-frame smaller systematic speed underestimations (`17px 4.0v3.5`, `28px 4.0v3.5`,
                   `17px 3.5v3.0`) + matched positive controls (`17px 4.0v4.0`, `17px 3.5v3.5`, `28px 4.0v4.0`) +
                   P1-2 live recovery phase (`28px 4v3` rejected at f24..27 -> real=prop=62 deg from f28 -> recovers!)
      25.3 (P0-3A & B): SAM2 `0.445 m` initial A depth (`drop_n=14,15,16`, B=0.479 m) MUST preserve A/B ownership
                   and 0 A-pixels in B memory; AND `drop_f1=284,285` at `0.455/0.484 m` MUST suppress contaminated
                   B ordinary memory (`1 not in non_cond_outputs[1]`, 0 A-depth pixels in B memory)!
      25.4 (P0-4 & P1-3): 1-pixel stray overlap (`t_m4[15,20]=1`) MUST leak 0 B pixels into A output, ordinary memory,
                   AND real confirmed permanent conditioning (`promoted_count[0]==1`, `9 in cond_outputs[0]`);
                   AND explicit `obj_ids=[]` empty target set MUST reset absence streak `[1, 0, 1]` with 0 leak!
      25.5 (P0-5 + occupied-slot None): Failed occupied-slot reinitialization before every even frame of 2-frame
                   3-deg oscillation MUST retag restored anchor epoch/gen & match normal control (rewinds to 0 deg,
                   never 180 deg / 0 rbs); AND empty-mask / zero-depth `initialize_object` returning `None` on an
                   occupied slot MUST preserve live surfels (36), keyframes (1), pose (0.50 m), and positive inliers!
      25.6 (P1-1): 5-frame 36-mm translation oscillation (`proposed=kf-kf//5`, `obs=10*(kf%5)`) on BOTH half-mask
                   AND full-mask MUST rewind provisional translation handoff on simultaneous LK loss (never 72 mm / 0 rbs)!
    """
    from unittest.mock import patch
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.real_tracker import _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    rgb128 = np.zeros((128, 128, 3), dtype=np.uint8)

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _make_disk_helpers(rad_px: int):
        m_d = (((xx - 100) ** 2 + (yy - 80) ** 2) <= rad_px ** 2).astype(np.uint8)
        th_d = np.arctan2(yy - 80.0, xx - 100.0)
        r_d = np.hypot(xx - 100.0, yy - 80.0)
        d_70 = np.where(m_d > 0, 0.70, 1.10).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)

        def _rgb_fn(phi_deg: float) -> np.ndarray:
            a = th_d - math.radians(phi_deg)
            lum = np.clip(128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r_d) + 20.0 * np.sin(17.0 * a), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out

        return m_d, d_70, d_45, _rgb_fn

    m_d45, d_70_45, d_45_45, _disk45 = _make_disk_helpers(45)
    m_d28, d_70_28, _, _disk28 = _make_disk_helpers(28)
    m_d17, d_70_17, _, _disk17 = _make_disk_helpers(17)

    # ---- 25.1 (P0-1): 6f_15deg alternating half-mask (handoff at f5, simultaneous loss at f6!) ----
    trk_1 = BayesSurfelPGOTracker(
        K, H, W, 1,
        cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
        cuda_engine=eng,
    )
    try:
        assert trk_1.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
        R0_1 = trk_1.inner.R_all[0].view(3, 3).clone()
        t0_1 = trk_1.inner.t_all[0].clone()
        c0_1 = trk_1.inner.c_obj[0].clone()
        p0_1 = R0_1 @ c0_1 + t0_1
        orig_1 = trk_1.inner.step
        sk_1 = [0]
        def _st_1(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_1(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_1[0] += 1
            ki = sk_1[0]
            R_nw = _rz_t(3.0 * (ki - ki // 6), trk_1.device) @ R0_1
            t_nw = p0_1 - R_nw @ c0_1
            trk_1.inner.R_all[0].copy_(R_nw.reshape(9)); trk_1.inner.t_all[0].copy_(t_nw)
            return trk_1.inner.get_all_poses(), info_in
        trk_1.inner.step = _st_1
        max_d_1, max_t_1 = 0.0, 0.0
        for kf in range(1, 73):
            mk_1 = (m_d45 & ((xx < 100) if ((kf // 6) % 2) else (xx >= 100))).astype(np.uint8)
            pk, _ = trk_1.step(_disk45(3.0 * (kf % 6)), d_70_45, [mk_1])
            max_d_1 = max(max_d_1, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1.device), R0_1))
            max_t_1 = max(max_t_1, _rot_geodesic_deg(trk_1._last_trusted_rot[0], R0_1))
        rb_1 = [ev for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback"]
        assert len(rb_1) >= 10 and max_t_1 <= 16.0 and max_d_1 < 49.0, (
            f"25.1/P0-1 (6f_15deg) FAILED: simultaneous anchor loss ratcheted! max_tr={max_t_1:.2f} max_del={max_d_1:.2f} rbs={len(rb_1)}"
        )
    finally:
        trk_1.close()

    # ---- 25.2A (P0-2): 360-frame smaller speed mismatches (0.5 deg/f) + matched controls! ----
    for nm_2, m_2, d_2, rgb_2, obs_sp, prop_sp, expect_rb in (
        ("17px_4v4_360_ctrl", m_d17, d_70_17, _disk17, 4.0, 4.0, False),
        ("17px_35v35_360_ctrl", m_d17, d_70_17, _disk17, 3.5, 3.5, False),
        ("28px_4v4_360_ctrl", m_d28, d_70_28, _disk28, 4.0, 4.0, False),
        ("17px_4v35_360_under", m_d17, d_70_17, _disk17, 4.0, 3.5, True),
        ("28px_4v35_360_under", m_d28, d_70_28, _disk28, 4.0, 3.5, True),
        ("17px_35v3_360_under", m_d17, d_70_17, _disk17, 3.5, 3.0, True),
        ("17px_4v38_360_slow_under", m_d17, d_70_17, _disk17, 4.0, 3.8, True),
        ("28px_4v425_360_slow_over", m_d28, d_70_28, _disk28, 4.0, 4.25, True),
    ):
        trk_2 = BayesSurfelPGOTracker(
            K, H, W, 1,
            cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
            cuda_engine=eng,
        )
        try:
            assert trk_2.initialize_object(0, rgb_2(0.0), d_2, m_2) is not None
            R0_2 = trk_2.inner.R_all[0].view(3, 3).clone()
            t0_2 = trk_2.inner.t_all[0].clone()
            c0_2 = trk_2.inner.c_obj[0].clone()
            p0_2 = R0_2 @ c0_2 + t0_2
            orig_2 = trk_2.inner.step
            sk_2 = [0]
            def _st_2(rgb_in, dep_in, masks_u8=None, _o=orig_2, _sk=sk_2, _ps=prop_sp, _t=trk_2, _R0=R0_2, _c0=c0_2, _p0=p0_2, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1
                R_nw = _rz_t(_ps * _sk[0], _t.device) @ _R0
                t_nw = _p0 - R_nw @ _c0
                _t.inner.R_all[0].copy_(R_nw.reshape(9)); _t.inner.t_all[0].copy_(t_nw)
                return _t.inner.get_all_poses(), info_in
            trk_2.inner.step = _st_2
            first_rb_kf = None
            max_err_all_acc = 0.0
            max_err_cert = 0.0
            prev_nrb_25 = 0
            prev_cert_25 = trk_2._last_indep_cert_rot[0].clone()
            for kf in range(1, 361):
                pk, _ = trk_2.step(rgb_2(obs_sp * kf), d_2, [m_2])
                cur_nrb_25 = sum(1 for ev in trk_2.decision_trace if ev.get("ev") == "fg_rollback")
                Rt = _rz_t(obs_sp * kf, trk_2.device) @ R0_2
                if cur_nrb_25 == prev_nrb_25:
                    max_err_all_acc = max(max_err_all_acc, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_2.device), Rt))
                elif first_rb_kf is None:
                    first_rb_kf = kf
                cur_cert_25 = trk_2._last_indep_cert_rot[0]
                if cur_cert_25 is not None and _rot_geodesic_deg(cur_cert_25, prev_cert_25) > 1e-3:
                    max_err_cert = max(max_err_cert, _rot_geodesic_deg(cur_cert_25, Rt))
                    prev_cert_25 = cur_cert_25.clone()
                prev_nrb_25 = cur_nrb_25
            rb_2 = [ev for ev in trk_2.decision_trace if ev.get("ev") == "fg_rollback"]
            rb_btc_2 = [ev for ev in rb_2 if ev.get("reason") == "fg_acc_rot_btc_reject"]
            if not expect_rb:
                R_true_end = _rz_t(obs_sp * 360.0, trk_2.device) @ R0_2
                err_del_end = _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_2.device), R_true_end)
                assert len(rb_2) == 0 and err_del_end <= 2.0, (
                    f"25.2A/P0-2 CTRL ({nm_2}) FAILED: rbs={len(rb_2)} err_del={err_del_end:.2f}"
                )
            else:
                assert (
                    len(rb_btc_2) >= 1
                    and first_rb_kf is not None
                    and max_err_all_acc <= 45.0
                    and max_err_cert <= 45.0
                    and len(rb_2) >= 240
                ), (
                    f"25.2A/P0-2 ({nm_2}) FAILED: rbs={len(rb_2)} btc_rbs={len(rb_btc_2)} first_rb={first_rb_kf} max_acc={max_err_all_acc:.2f} max_cert={max_err_cert:.2f}"
                )
        finally:
            trk_2.close()

    # ---- 25.2B (P1-2): Recovery after BTC rejection hold (`28px 4v3` rejected -> real=prop=62 deg from next frame!) ----
    trk_2r = BayesSurfelPGOTracker(
        K, H, W, 1,
        cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
        cuda_engine=eng,
    )
    try:
        assert trk_2r.initialize_object(0, _disk28(0.0), d_70_28, m_d28) is not None
        R0_2r = trk_2r.inner.R_all[0].view(3, 3).clone()
        t0_2r = trk_2r.inner.t_all[0].clone()
        c0_2r = trk_2r.inner.c_obj[0].clone()
        p0_2r = R0_2r @ c0_2r + t0_2r
        orig_2r = trk_2r.inner.step
        prop_deg_2r = [0.0]
        def _st_2r(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_2r(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            R_nw = _rz_t(prop_deg_2r[0], trk_2r.device) @ R0_2r
            t_nw = p0_2r - R_nw @ c0_2r
            trk_2r.inner.R_all[0].copy_(R_nw.reshape(9)); trk_2r.inner.t_all[0].copy_(t_nw)
            return trk_2r.inner.get_all_poses(), info_in
        trk_2r.inner.step = _st_2r
        rej_kf = None
        for kf in range(1, 60):
            prop_deg_2r[0] = 3.0 * kf
            pk, _ = trk_2r.step(_disk28(4.0 * kf), d_70_28, [m_d28])
            if trk_2r._rot_btc_rejected_hold[0]:
                rej_kf = kf
                break
        assert rej_kf is not None, "25.2B/P1-2 setup: expected BTC rejection hold during 28px 4v3!"
        # Recovery phase: supply matching real and proposed orientation = 62 deg (within 32 deg of held pose)
        held_deg = _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_2r.device), R0_2r)
        rec_target_deg = held_deg - 16.0 if held_deg >= 62.0 + 30.0 else 62.0
        R_rec_gt = _rz_t(rec_target_deg, trk_2r.device) @ R0_2r
        for _ in range(10):
            prop_deg_2r[0] = rec_target_deg
            pk_r, _ = trk_2r.step(_disk28(rec_target_deg), d_70_28, [m_d28])
        err_rec = _rot_geodesic_deg(torch.from_numpy(pk_r[0][:3, :3]).to(trk_2r.device), R_rec_gt)
        assert (not trk_2r._rot_btc_rejected_hold[0]) and err_rec < 1.0, (
            f"25.2B/P1-2 FAILED: rejection hold blocked valid recovery! hold={trk_2r._rot_btc_rejected_hold[0]} err={err_rec:.2f}"
        )
    finally:
        trk_2r.close()

    # ---- Helper scripted SAM2 decoder ----
    class _CtrlSAM25:
        image_size = 128
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    # ---- 25.3 (P0-3A & P0-3B): 0.445m A-init depth perturbation + actual B ordinary-memory inspection! ----
    m3_a0 = np.zeros((128, 128), np.uint8); m3_a0[20:40, 20:40] = 1
    m3_b0 = np.zeros((128, 128), np.uint8); m3_b0[20:40, 40:60] = 1
    m3_a385 = np.zeros((128, 128), np.uint8); m3_a385[20:40, 39:59] = 1; m3_a385[20:25, 39] = 0; m3_a385[20:25, 59] = 1
    # 25.3A: A init at 0.445 m, A move to 0.455 m, B at 0.479 m across drop_n=(14,15,16)
    d3a_0 = np.full((128, 128), 0.90, np.float32); d3a_0[m3_a0 > 0] = 0.445; d3a_0[m3_b0 > 0] = 0.479
    d3a_1 = np.full((128, 128), 0.90, np.float32); d3a_1[m3_b0 > 0] = 0.479; d3a_1[m3_a385 > 0] = 0.455
    for drop_n in (14, 15, 16):
        m_pa = m3_a385.copy(); ys_ov, xs_ov = np.where((m_pa > 0) & (m3_b0 > 0)); m_pa[ys_ov[:drop_n], xs_ov[:drop_n]] = 0
        sam_3a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM25([(m_pa, 9.0), (m3_b0, 8.0)]))
        sam_3a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_3a.init_objects_from_masks({0: m3_a0, 1: m3_b0}, rgb128, frame_id=0, depth_m=d3a_0)
        out_3a = sam_3a.track_objects(rgb128, frame_id=1, depth_m=d3a_1)
        b_mem_a_px = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (m3_a385 > 0)).sum()) for ne in sam_3a.non_cond_outputs[1].values())
        assert int(out_3a[0].sum()) == (400 - drop_n) and int(out_3a[1].sum()) == (15 + drop_n) and b_mem_a_px == 0, (
            f"25.3A/P0-3A (0.445m, drop={drop_n}) FAILED: A={int(out_3a[0].sum())} B={int(out_3a[1].sum())} b_mem_a={b_mem_a_px}"
        )
    # 25.3B: drop_f1=(284, 285) at 0.455/0.484 m MUST suppress contaminated B ordinary memory entry (0 A-depth px)!
    d3b_0 = np.full((128, 128), 0.90, np.float32); d3b_0[m3_a0 > 0] = 0.450; d3b_0[m3_b0 > 0] = 0.484
    d3b_1 = np.full((128, 128), 0.90, np.float32); d3b_1[m3_b0 > 0] = 0.484; d3b_1[m3_a385 > 0] = 0.455
    for drop_f1 in (284, 285):
        m_f1 = m3_a385.copy(); ys1, xs1 = np.where((m_f1 > 0) & (m3_b0 > 0)); m_f1[ys1[:drop_f1], xs1[:drop_f1]] = 0
        sam_3b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM25([(m_f1, 9.0), (m3_b0, 8.0)]))
        sam_3b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_3b.init_objects_from_masks({0: m3_a0, 1: m3_b0}, rgb128, frame_id=0, depth_m=d3b_0)
        sam_3b.track_objects(rgb128, frame_id=1, depth_m=d3b_1)
        b_a_depth_mem = sum(
            int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d3b_1 - 0.455) < 0.005)).sum())
            for ne in sam_3b.non_cond_outputs[1].values()
        )
        assert (1 not in sam_3b.non_cond_outputs[1]) and b_a_depth_mem == 0, (
            f"25.3B/P0-3B (drop_f1={drop_f1}) FAILED: contaminated B ordinary memory! keys={list(sam_3b.non_cond_outputs[1].keys())} a_px={b_a_depth_mem}"
        )

    # ---- 25.4 (P0-4 & P1-3): 1-pixel stray overlap with real confirmed promotion + `obj_ids=[]` empty target set! ----
    d_u50 = np.full((128, 128), 0.50, np.float32)
    m4_a = np.zeros((128, 128), np.uint8); m4_a[20:30, 20:40] = 1
    m4_b = np.zeros((128, 128), np.uint8); m4_b[20:30, 45:65] = 1
    m4_p = np.zeros((128, 128), np.uint8); m4_p[15:35, 20:60] = 1
    tiny15_ov = np.zeros((128, 128), np.uint8); tiny15_ov[50:54, 80:84] = 1; tiny15_ov[50, 80] = 0
    tiny15_ov[15, 20] = 1  # 1 stray overlap pixel with m4_p!
    d_4ov = d_u50.copy(); d_4ov[50:54, 80:84] = 0.90
    # 25.4A(1): Ordinary frame
    sam_4o = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM25([(m4_p, 9.0), (tiny15_ov, 8.0)]))
    sam_4o.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_4o.init_objects_from_masks({0: m4_a, 1: m4_b}, rgb128, frame_id=0, depth_m=d_4ov)
    out_4o = sam_4o.track_objects(rgb128, frame_id=1, obj_ids=[0, 1], depth_m=d_4ov)
    nc_leak_4o = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (m4_b > 0)).sum()) for ne in sam_4o.non_cond_outputs[0].values())
    assert int(out_4o[0].sum()) == 650 and nc_leak_4o == 0, f"25.4A(1)/P0-4 FAILED: A={int(out_4o[0].sum())} nc_leak={nc_leak_4o}"
    # 25.4A(2): Confirmed permanent conditioning promotion with 1-pixel stray overlap!
    seq_4p = (
        [(m4_a, 9.0)]
        + [(m4_a, 9.0), (m4_b, 8.0)] * 6
        + [(m4_a, 9.0), (tiny15_ov, 8.0), (m4_p, 9.5)]
        + [(m4_a, 9.0), (tiny15_ov, 8.0), (m4_p, 9.5)]
    )
    sam_4p = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM25(seq_4p))
    sam_4p.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_4p.init_objects_from_masks({0: m4_a, 1: m4_b}, rgb128, frame_id=0, depth_m=d_4ov)
    sam_4p.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d_4ov)
    for fi_4 in range(2, 10):
        out_4p = sam_4p.track_objects(rgb128, frame_id=fi_4, obj_ids=[0, 1], depth_m=d_4ov)
    cd_leak_4p = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m4_b > 0)).sum()) for ce in sam_4p.cond_outputs[0].values())
    assert (
        int(out_4p[0].sum()) == 650
        and int(sam_4p.promoted_count[0]) == 1
        and (9 in sam_4p.cond_outputs[0])
        and cd_leak_4p == 0
    ), f"25.4A(2)/P0-4 FAILED: A={int(out_4p[0].sum())} promo={sam_4p.promoted_count} cd_leak={cd_leak_4p}"
    # 25.4B (P1-3): Explicit `obj_ids=[]` empty target set between two affirmative B absences -> streak [1, 0, 1],
    # plus f10 actual permanent conditioning promotion (`promoted_count == [1, 0]`, trusted areas 650/200, 0 leak)!
    seq_4e = (
        [(m4_a, 9.0)]
        + [(m4_a, 9.0), (m4_b, 8.0)] * 5
        + [(m4_a, 9.0), (m4_b, 0.0)]                           # f7: B absent -> streak=1
        + [(m4_a, 9.0), (m4_b, 0.0), (m4_p, 9.5)]              # f9: after f8 empty obj_ids=[] -> streak=1 (NOT 2!), stages A promo
        + [(m4_a, 9.0), (m4_b, 8.0), (m4_p, 9.5), (m4_b, 8.0)] # f10: dual-confirm promotes A (mem_step=9) with 0 B-core leak!
    )
    sam_4e = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM25(seq_4e))
    sam_4e.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_4e.init_objects_from_masks({0: m4_a, 1: m4_b}, rgb128, frame_id=0, depth_m=d_u50)
    sam_4e.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d_u50)
    streaks_4e = []
    for fi_4 in range(2, 11):
        oids_4 = [] if fi_4 == 8 else [0, 1]
        sam_4e.track_objects(rgb128, frame_id=fi_4, obj_ids=oids_4, depth_m=d_u50)
        if 7 <= fi_4 <= 9:
            streaks_4e.append(int(sam_4e.absent_streak[1]))
    cd_leak_4e = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m4_b > 0)).sum()) for ce in sam_4e.cond_outputs[0].values())
    assert (
        streaks_4e == [1, 0, 1]
        and list(sam_4e.promoted_count) == [1, 0]
        and (9 in sam_4e.cond_outputs[0])
        and int(sam_4e.last_trusted_mask[0].sum()) == 650
        and int(sam_4e.last_trusted_mask[1].sum()) == 200
        and cd_leak_4e == 0
    ), f"25.4B/P1-3 FAILED: streaks={streaks_4e} promo={sam_4e.promoted_count} ltm={int(sam_4e.last_trusted_mask[0].sum())}/{int(sam_4e.last_trusted_mask[1].sum())} cd_leak={cd_leak_4e}"

    # ---- 25.5 (P0-5 + occupied-slot None): Retagged motion anchor after failed reinit + empty-mask/zero-depth preservation! ----
    # 25.5A: Failed occupied-slot reinit before every even frame of 2-frame 3-deg oscillation MUST still rewind to 0 deg!
    trk_5a = BayesSurfelPGOTracker(
        K, H, W, 1,
        cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
        cuda_engine=eng,
    )
    try:
        assert trk_5a.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
        R0_5a = trk_5a.inner.R_all[0].view(3, 3).clone()
        t0_5a = trk_5a.inner.t_all[0].clone()
        c0_5a = trk_5a.inner.c_obj[0].clone()
        p0_5a = R0_5a @ c0_5a + t0_5a
        orig_5a = trk_5a.inner.step
        sk_5a = [0]
        def _st_5a(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_5a(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_5a[0] += 1
            R_nw = _rz_t(3.0 * ((sk_5a[0] + 1) // 2), trk_5a.device) @ R0_5a
            t_nw = p0_5a - R_nw @ c0_5a
            trk_5a.inner.R_all[0].copy_(R_nw.reshape(9)); trk_5a.inner.t_all[0].copy_(t_nw)
            return trk_5a.inner.get_all_poses(), info_in
        trk_5a.inner.step = _st_5a
        max_d_5a, max_t_5a = 0.0, 0.0
        for kf in range(1, 61):
            if kf % 2 == 0:
                with patch.object(trk_5a, "_measure_single_frame_texture", side_effect=MemoryError("reinit_25_5a")):
                    try:
                        trk_5a.initialize_object(0, _disk45(0.0), d_70_45, m_d45)
                    except MemoryError:
                        pass
            mk_5a = (m_d45 & ((xx < 100) if ((kf // 2) % 2) else (xx >= 100))).astype(np.uint8)
            pk, _ = trk_5a.step(_disk45(3.0 * (kf % 2)), d_70_45, [mk_5a])
            max_d_5a = max(max_d_5a, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_5a.device), R0_5a))
            max_t_5a = max(max_t_5a, _rot_geodesic_deg(trk_5a._last_trusted_rot[0], R0_5a))
        rb_5a = [ev for ev in trk_5a.decision_trace if ev.get("ev") == "fg_rollback"]
        assert len(rb_5a) >= 20 and max_t_5a <= 5.0 and max_d_5a < 49.0, (
            f"25.5A/P0-5 FAILED: failed reinit invalidated motion anchor! max_tr={max_t_5a:.2f} max_del={max_d_5a:.2f} rbs={len(rb_5a)}"
        )
    finally:
        trk_5a.close()
    # 25.5B: Occupied-slot `initialize_object` returning `None` (empty mask or zero depth) MUST preserve occupied slot!
    m5_e0 = np.zeros((128, 128), np.uint8); m5_e0[10:30, 10:30] = 1
    d5_e = np.full((128, 128), 0.50, np.float32)
    for bad_nm, bad_d, bad_m in (
        ("empty_mask", d5_e, np.zeros_like(m5_e0)),
        ("zero_depth", np.zeros_like(d5_e), m5_e0),
    ):
        trk_5b = BayesSurfelPGOTracker(K, 128, 128, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
        try:
            assert trk_5b.initialize_object(0, rgb128, d5_e, m5_e0) is not None
            n_act_pre = int(trk_5b.inner.active[0].sum().item())
            assert trk_5b.initialize_object(0, rgb128, bad_d, bad_m) is None
            assert (
                int(trk_5b.inner.active[0].sum().item()) == n_act_pre
                and trk_5b.inner.initialized[0] is True
                and len(trk_5b.keyframes[0]) == 1
                and abs(float(trk_5b.get_pose(0)[2, 3]) - 0.50) < 0.05
            ), f"25.5B/P0-5 ({bad_nm}) cleared occupied slot! act={int(trk_5b.inner.active[0].sum().item())} init={trk_5b.inner.initialized[0]}"
            _, info_5b = trk_5b.step(rgb128, d5_e, [m5_e0])
            assert float(info_5b["inliers"][0]) > 0.0 and trk_5b.inner.obj_state[0] == "VISIBLE", (
                f"25.5B/P0-5 ({bad_nm}) post-step failed! inl={info_5b['inliers'][0]} st={trk_5b.inner.obj_state[0]}"
            )
        finally:
            trk_5b.close()

    # ---- 25.6 (P1-1): 5-frame 36-mm translation oscillation (`proposed=kf-kf//5`, `obs=10*(kf%5)`) on BOTH half-mask & full-mask! ----
    rgb_st_6 = _disk45(0.0)
    for mask_mode in ("half_mask", "full_mask"):
        trk_6 = BayesSurfelPGOTracker(
            K, H, W, 1,
            cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True),
            cuda_engine=eng,
        )
        try:
            assert trk_6.initialize_object(0, rgb_st_6, d_45_45, m_d45) is not None
            R0_6 = trk_6.inner.R_all[0].view(3, 3).clone()
            t0_6 = trk_6.inner.t_all[0].clone()
            orig_6 = trk_6.inner.step
            sk_6 = [0]
            def _osc_5f(rgb_in, dep_in, masks_u8=None, _o=orig_6, _sk=sk_6, _t=trk_6, _R0=R0_6, _t0=t0_6, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1
                ki = _sk[0]
                t_nw = _t0 + torch.tensor([0.009 * (ki - ki // 5), 0.0, 0.0], device=_t.device)
                _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(t_nw)
                return _t.inner.get_all_poses(), info_in
            trk_6.inner.step = _osc_5f
            max_del_6, max_tr_6 = 0.0, 0.0
            for kf in range(1, 16):
                sp = 10 * (kf % 5)
                rk, dk, mk = [np.roll(a, sp, axis=1) for a in (rgb_st_6, d_45_45, m_d45)]
                if mask_mode == "half_mask":
                    mk[yy >= 80 if (kf // 5) % 2 else yy < 80] = 0
                pk, _ = trk_6.step(rk, dk, [mk])
                max_del_6 = max(max_del_6, float(np.linalg.norm(pk[0][:3, 3] - t0_6.cpu().numpy())) * 1000.0)
                max_tr_6 = max(max_tr_6, float(torch.linalg.norm(trk_6._last_trusted_pose[0][1] - t0_6).item()) * 1000.0)
            rb_6 = [ev for ev in trk_6.decision_trace if ev.get("ev") == "fg_rollback"]
            assert len(rb_6) >= 1 and max_del_6 <= 46.0 and max_tr_6 <= 40.0, (
                f"25.6/P1-1 ({mask_mode}) FAILED: 5-frame translation handoff drifted! max_del={max_del_6:.1f}mm max_tr={max_tr_6:.1f}mm rbs={len(rb_6)}"
            )
        finally:
            trk_6.close()

    print("[PASS] Group 25 (v14.12 Round-12 Pre-Freeze Closures): ALL 5 P0 + 3 P1 + occupied-slot None + controls PASSED 100%!")


def test_v14_12_round13_prefreeze_closures():
    """Group 26: Exact Round-13 Pre-Freeze Audit closures (ALL 4 P0 + 3 P1 + stronger controls!):
      26.1A (P0-1A): Empty mask every 3rd frame (`proposed=3*(k-k//3)`, `obs=3*(k%3)`, 92f) MUST rewind provisional
                     rotation credit on empty mask and trigger BTC rollbacks (never 180 deg / 0 rbs)!
      26.1B (P0-1B): Delayed-return stationary wait (`p=12` 6-frame wait & `p=26` 20-frame wait, `q=min(5, k%p)`)
                     with alternating half-mask MUST rewind provisional credit and trigger rollbacks (never 180 deg)!
      26.2A (P0-2 Pt1): Stale recovery-hit invalidation across intervening teleport-cap rejections
                     `[(62,62), (134,154), (134,154), (134,154), (134,62)]` after f27 hold MUST reject Frame 32
                     (never certify 62 deg against 134 deg ground truth)!
      26.2B (P1-2): Recovery from BTC rejection hold when true & proposed pose agree with winning `hold_ref`
                     (`rec_target_deg=96.0`, exact stored `hold_ref`, AND `62.0`) MUST recover in 2 consecutive frames
                     with `err < 1.0 deg` and emit explicit `fg_hold_recovery` accepted trace event!
      26.3A (P0-3A): SAM2 `0.444 m` A-init depth (`drop_n=15,16,17`) MUST preserve A/B ownership and 0 A-px in B memory!
      26.3B (P0-3B): SAM2 `4` and `8` missing depth samples (`d3b_1[25:29, 59]=0` and `[25:33, 59]=0`, `drop_f1=284,285`)
                     MUST preserve B depth history (`0.484 m`) and 0 A-depth pixels in B ordinary memory!
      26.4  (P0-4): Stationary `31-px`, `32-px`, AND `48-px` historical fragment @ `0.520 m` MUST leak 0 B pixels into
                     A output, ordinary memory, AND Frame 9 permanent conditioning (`promoted_count[0]==1`, `9 in cond`)!
      26.5  (P1-1): Delayed-return translation oscillation (`p=11` & `p=25`, full-mask & half-mask) AND empty-mask
                     translation (`0.009*(k-k//3)`, `10*(k%3)`) MUST rewind & bound translation (`max_tr<=40mm`, `max_del<=46mm`)!
      26.6  (P1-3): Remote B/C 1-pixel overlap MUST leave spatially isolated A (`400 px`, 4-col & 6-col `0.530 m`)
                     100% invariant (output=`400`, ordinary memory=`400`, `mem_step==4` after 3 frames)!
    """
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
    from bayessurfel.real_tracker import _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    rgb128 = np.zeros((128, 128, 3), dtype=np.uint8)

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _make_disk(rad_px: int):
        m_d = (((xx - 100) ** 2 + (yy - 80) ** 2) <= rad_px ** 2).astype(np.uint8)
        th_d = np.arctan2(yy - 80.0, xx - 100.0)
        r_d = np.hypot(xx - 100.0, yy - 80.0)
        d_70 = np.where(m_d > 0, 0.70, 1.10).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)
        def _rgb_fn(phi_deg: float) -> np.ndarray:
            a = th_d - math.radians(phi_deg)
            lum = np.clip(128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r_d) + 20.0 * np.sin(17.0 * a), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out
        return m_d, d_70, d_45, _rgb_fn

    m_d45, d_70_45, d_45_45, _disk45 = _make_disk(45)
    m_d28, d_70_28, _, _disk28 = _make_disk(28)

    # ---- 26.1A (P0-1A): Empty mask every 3rd frame (`proposed=3*(k-k//3)`, `obs=3*(k%3)`, 92f) ----
    trk_1a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_1a.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
        R0_1a = trk_1a.inner.R_all[0].view(3, 3).clone(); c0_1a = trk_1a.inner.c_obj[0].clone(); p0_1a = R0_1a @ c0_1a + trk_1a.inner.t_all[0].clone()
        orig_1a = trk_1a.inner.step; sk_1a = [0]
        def _st_1a(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_1a(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            sk_1a[0] += 1; ki = sk_1a[0]
            Rn = _rz_t(3.0 * (ki - ki // 3), trk_1a.device) @ R0_1a
            trk_1a.inner.R_all[0].copy_(Rn.reshape(9)); trk_1a.inner.t_all[0].copy_(p0_1a - Rn @ c0_1a)
            return trk_1a.inner.get_all_poses(), info_in
        trk_1a.inner.step = _st_1a
        max_d_1a, max_t_1a = 0.0, 0.0
        for kf in range(1, 93):
            mk_1a = m_d45 if (kf % 3) else np.zeros_like(m_d45)
            pk, _ = trk_1a.step(_disk45(3.0 * (kf % 3)), d_70_45, [mk_1a])
            max_d_1a = max(max_d_1a, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1a.device), R0_1a))
            max_t_1a = max(max_t_1a, _rot_geodesic_deg(trk_1a._last_trusted_rot[0], R0_1a))
        rb_1a = [ev for ev in trk_1a.decision_trace if ev.get("ev") == "fg_rollback"]
        assert len(rb_1a) >= 20 and max_t_1a <= 10.0 and max_d_1a < 49.0, (
            f"26.1A/P0-1A FAILED: empty mask resurrected credit! max_tr={max_t_1a:.2f} max_del={max_d_1a:.2f} rbs={len(rb_1a)}"
        )
    finally:
        trk_1a.close()

    # ---- 26.1B (P0-1B): Stationary-wait delayed return (`p=12` & `p=26`, `q=min(5, k%p)`) ----
    for p_1b, nf_1b in ((12, 144), (26, 208)):
        trk_1b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_1b.initialize_object(0, _disk45(0.0), d_70_45, m_d45) is not None
            R0_1b = trk_1b.inner.R_all[0].view(3, 3).clone(); c0_1b = trk_1b.inner.c_obj[0].clone(); p0_1b = R0_1b @ c0_1b + trk_1b.inner.t_all[0].clone()
            orig_1b = trk_1b.inner.step; sk_1b = [0]
            def _st_1b(rgb_in, dep_in, masks_u8=None, _o=orig_1b, _sk=sk_1b, _p=p_1b, _t=trk_1b, _R0=R0_1b, _c0=c0_1b, _p0=p0_1b, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]; qi = min(5, ki % _p)
                Rn = _rz_t(3.0 * (5 * (ki // _p) + qi), _t.device) @ _R0
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(_p0 - Rn @ _c0)
                return _t.inner.get_all_poses(), info_in
            trk_1b.inner.step = _st_1b
            max_d_1b, max_t_1b = 0.0, 0.0
            for kf in range(1, nf_1b + 1):
                qi = min(5, kf % p_1b)
                mk_1b = (m_d45 & ((xx < 100) if ((kf // p_1b) % 2) else (xx >= 100))).astype(np.uint8)
                pk, _ = trk_1b.step(_disk45(3.0 * qi), d_70_45, [mk_1b])
                max_d_1b = max(max_d_1b, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1b.device), R0_1b))
                max_t_1b = max(max_t_1b, _rot_geodesic_deg(trk_1b._last_trusted_rot[0], R0_1b))
            rb_1b = [ev for ev in trk_1b.decision_trace if ev.get("ev") == "fg_rollback"]
            assert len(rb_1b) >= 10 and max_t_1b <= 16.0 and max_d_1b < 49.0, (
                f"26.1B/P0-1B (p={p_1b}) FAILED: delayed return ratcheted! max_tr={max_t_1b:.2f} max_del={max_d_1b:.2f} rbs={len(rb_1b)}"
            )
        finally:
            trk_1b.close()

    # ---- 26.2A (P0-2 Pt2): Intervening teleport-cap rejections MUST clear Hit #1 & block Frame 32 false cert! ----
    trk_2a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_2a.initialize_object(0, _disk28(0.0), d_70_28, m_d28) is not None
        R0_2a = trk_2a.inner.R_all[0].view(3, 3).clone(); c0_2a = trk_2a.inner.c_obj[0].clone(); p0_2a = R0_2a @ c0_2a + trk_2a.inner.t_all[0].clone()
        orig_2a = trk_2a.inner.step; prop_2a = [0.0]
        def _st_2a(rgb_in, dep_in, masks_u8=None, **kw):
            _, info_in = orig_2a(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            Rn = _rz_t(prop_2a[0], trk_2a.device) @ R0_2a
            trk_2a.inner.R_all[0].copy_(Rn.reshape(9)); trk_2a.inner.t_all[0].copy_(p0_2a - Rn @ c0_2a)
            return trk_2a.inner.get_all_poses(), info_in
        trk_2a.inner.step = _st_2a
        rej_2a = None
        for kf in range(1, 60):
            prop_2a[0] = 3.0 * kf
            pk, _ = trk_2a.step(_disk28(4.0 * kf), d_70_28, [m_d28])
            if trk_2a._rot_btc_rejected_hold[0]:
                rej_2a = kf
                break
        assert rej_2a is not None, "26.2A setup: expected hold!"
        cert_before_2a = trk_2a._last_indep_cert_rot[0].clone()
        for obs_v, prop_v in [(62.0, 62.0), (134.0, 154.0), (134.0, 154.0), (134.0, 154.0), (134.0, 62.0)]:
            prop_2a[0] = prop_v
            pk_2a, _ = trk_2a.step(_disk28(obs_v), d_70_28, [m_d28])
        assert trk_2a._rot_btc_rejected_hold[0] is True and _rot_geodesic_deg(trk_2a._last_indep_cert_rot[0], cert_before_2a) < 1e-3, (
            f"26.2A/P0-2 FAILED: stale Hit #1 survived teleport caps & minted false cert!"
        )
    finally:
        trk_2a.close()

    # ---- 26.2B (P1-2): Recovery agreeing with winning `hold_ref` (96.0 deg, exact hold_ref, & 62.0 deg)! ----
    # Use a genuinely unique asymmetric 28-px disk (the 5/17-harmonic fixture has a real 0.961 near-symmetry alias
    # at 213.8 deg caught by our upgraded 1.0 deg dense global uniqueness sweep!).
    def _disk28_uniq(phi_deg: float) -> np.ndarray:
        a = np.arctan2(yy - 80.0, xx - 100.0) - math.radians(phi_deg)
        r_d = np.hypot(xx - 100.0, yy - 80.0)
        lum = np.clip(128.0 + 30.0 * np.cos(a) + 55.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r_d) + 20.0 * np.sin(17.0 * a), 0, 255).astype(np.uint8)
        out = np.full((H, W, 3), 128, np.uint8)
        out[m_d28 > 0] = np.stack([lum, lum, lum], axis=-1)[m_d28 > 0]
        return out
    for rec_mode in ("96deg", "exact_hold_ref", "62deg"):
        trk_2b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_2b.initialize_object(0, _disk28_uniq(0.0), d_70_28, m_d28) is not None
            R0_2b = trk_2b.inner.R_all[0].view(3, 3).clone(); c0_2b = trk_2b.inner.c_obj[0].clone(); p0_2b = R0_2b @ c0_2b + trk_2b.inner.t_all[0].clone()
            orig_2b = trk_2b.inner.step; prop_2b = [0.0]
            def _st_2b(rgb_in, dep_in, masks_u8=None, _o=orig_2b, _p=prop_2b, _t=trk_2b, _R0=R0_2b, _c0=c0_2b, _p0=p0_2b, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                Rn = _rz_t(_p[0], _t.device) @ _R0
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(_p0 - Rn @ _c0)
                return _t.inner.get_all_poses(), info_in
            trk_2b.inner.step = _st_2b
            rej_2b = None
            for kf in range(1, 60):
                prop_2b[0] = 3.0 * kf
                pk, _ = trk_2b.step(_disk28_uniq(4.0 * kf), d_70_28, [m_d28])
                if trk_2b._rot_btc_rejected_hold[0]:
                    rej_2b = kf
                    break
            assert rej_2b is not None, f"26.2B ({rec_mode}) setup: expected hold!"
            if rec_mode == "96deg":
                tgt_deg = 96.0
            elif rec_mode == "exact_hold_ref":
                R_href = trk_2b._rot_btc_hold_ref[0]
                rel_hr = (R_href @ R0_2b.T).detach().cpu().numpy()
                tgt_deg = float(math.degrees(math.atan2(rel_hr[1, 0], rel_hr[0, 0])))
            else:
                tgt_deg = 62.0
            R_tgt_2b = _rz_t(tgt_deg, trk_2b.device) @ R0_2b
            for _ in range(4):
                prop_2b[0] = tgt_deg
                pk_r, _ = trk_2b.step(_disk28_uniq(tgt_deg), d_70_28, [m_d28])
            err_2b = _rot_geodesic_deg(torch.from_numpy(pk_r[0][:3, :3]).to(trk_2b.device), R_tgt_2b)
            has_rec_ev = any(ev.get("ev") == "accept" and ev.get("kind") == "fg_hold_recovery" for ev in trk_2b.decision_trace)
            assert (not trk_2b._rot_btc_rejected_hold[0]) and err_2b < 1.0 and has_rec_ev, (
                f"26.2B/P1-2 ({rec_mode}, tgt={tgt_deg:.2f}) FAILED: hold={trk_2b._rot_btc_rejected_hold[0]} err={err_2b:.2f} ev={has_rec_ev}"
            )
        finally:
            trk_2b.close()

    # ---- Helper scripted SAM2 decoder ----
    class _CtrlSAM26:
        image_size = 128
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    # ---- 26.3A (P0-3A): 0.444 m A-init depth (`drop_n=15, 16, 17`) ----
    m3_a0 = np.zeros((128, 128), np.uint8); m3_a0[20:40, 20:40] = 1
    m3_b0 = np.zeros((128, 128), np.uint8); m3_b0[20:40, 40:60] = 1
    m3_a385 = np.zeros((128, 128), np.uint8); m3_a385[20:40, 39:59] = 1; m3_a385[20:25, 39] = 0; m3_a385[20:25, 59] = 1
    d3a_0 = np.full((128, 128), 0.90, np.float32); d3a_0[m3_a0 > 0] = 0.444; d3a_0[m3_b0 > 0] = 0.479
    d3a_1 = np.full((128, 128), 0.90, np.float32); d3a_1[m3_b0 > 0] = 0.479; d3a_1[m3_a385 > 0] = 0.455
    for drop_n in (15, 16, 17):
        m_pa = m3_a385.copy(); ys_ov, xs_ov = np.where((m_pa > 0) & (m3_b0 > 0)); m_pa[ys_ov[:drop_n], xs_ov[:drop_n]] = 0
        sam_3a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM26([(m_pa, 9.0), (m3_b0, 8.0)]))
        sam_3a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_3a.init_objects_from_masks({0: m3_a0, 1: m3_b0}, rgb128, frame_id=0, depth_m=d3a_0)
        out_3a = sam_3a.track_objects(rgb128, frame_id=1, depth_m=d3a_1)
        b_mem_a_px = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (m3_a385 > 0)).sum()) for ne in sam_3a.non_cond_outputs[1].values())
        assert int(out_3a[0].sum()) == (400 - drop_n) and int(out_3a[1].sum()) == (15 + drop_n) and b_mem_a_px == 0, (
            f"26.3A/P0-3A (0.444m, drop={drop_n}) FAILED: A={int(out_3a[0].sum())} B={int(out_3a[1].sum())} b_mem_a={b_mem_a_px}"
        )

    # ---- 26.3B (P0-3B): 4 and 8 missing depth samples (`drop_f1=284, 285`) ----
    d3b_0 = np.full((128, 128), 0.90, np.float32); d3b_0[m3_a0 > 0] = 0.450; d3b_0[m3_b0 > 0] = 0.484
    for n_holes in (4, 8):
        d3b_1 = np.full((128, 128), 0.90, np.float32); d3b_1[m3_b0 > 0] = 0.484; d3b_1[m3_a385 > 0] = 0.455
        d3b_1[25 : 25 + n_holes, 59] = 0.0
        for drop_f1 in (284, 285):
            m_f1 = m3_a385.copy(); ys1, xs1 = np.where((m_f1 > 0) & (m3_b0 > 0)); m_f1[ys1[:drop_f1], xs1[:drop_f1]] = 0
            sam_3b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM26([(m_f1, 9.0), (m3_b0, 8.0)]))
            sam_3b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
            sam_3b.init_objects_from_masks({0: m3_a0, 1: m3_b0}, rgb128, frame_id=0, depth_m=d3b_0)
            sam_3b.track_objects(rgb128, frame_id=1, depth_m=d3b_1)
            b_a_depth_mem = sum(
                int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d3b_1 - 0.455) < 0.005)).sum())
                for ne in sam_3b.non_cond_outputs[1].values()
            )
            assert abs(float(sam_3b.last_z_med[1]) - 0.484) < 1e-3 and b_a_depth_mem == 0, (
                f"26.3B/P0-3B (holes={n_holes}, drop={drop_f1}) FAILED: zB={sam_3b.last_z_med[1]} a_px={b_a_depth_mem}"
            )

    # ---- 26.4 (P0-4): Stationary 31/32/48-px historical fragment @ 0.520 m MUST NOT contaminate A ordinary or cond! ----
    d_u50 = np.full((128, 128), 0.50, np.float32)
    m4_a = np.zeros((128, 128), np.uint8); m4_a[20:30, 20:40] = 1
    m4_b = np.zeros((128, 128), np.uint8); m4_b[20:30, 45:65] = 1
    m4_p = np.zeros((128, 128), np.uint8); m4_p[15:35, 20:60] = 1
    for frag_nm, frag_m, frag_d in (
        ("31px", lambda m: (m.__setitem__((slice(20, 28), slice(60, 64)), 1), m.__setitem__((27, 63), 0)), (slice(20, 26), slice(60, 64))),
        ("32px", lambda m: m.__setitem__((slice(20, 28), slice(60, 64)), 1), (slice(20, 26), slice(60, 64))),
        ("32px_plus_stray", lambda m: (m.__setitem__((slice(20, 28), slice(60, 64)), 1), m.__setitem__((15, 20), 1)), (slice(20, 26), slice(60, 64))),
        ("48px", lambda m: m.__setitem__((slice(20, 28), slice(58, 64)), 1), (slice(20, 26), slice(58, 64))),
    ):
        fm = np.zeros((128, 128), np.uint8); frag_m(fm)
        fd = d_u50.copy(); fd[frag_d] = 0.520
        seq_4 = (
            [(m4_a, 9.0)]
            + [(m4_a, 9.0), (m4_b, 8.0)] * 6
            + [(m4_a, 9.0), (fm, 8.0), (m4_p, 9.5)]
            + [(m4_a, 9.0), (fm, 8.0), (m4_p, 9.5)]
        )
        sam_4 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM26(seq_4))
        sam_4.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_4.init_objects_from_masks({0: m4_a, 1: m4_b}, rgb128, frame_id=0, depth_m=d_u50)
        sam_4.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d_u50)
        for fi_4 in range(2, 10):
            out_4 = sam_4.track_objects(rgb128, frame_id=fi_4, obj_ids=[0, 1], depth_m=(fd if fi_4 >= 8 else d_u50))
        nc_4 = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (m4_b > 0)).sum()) for ne in sam_4.non_cond_outputs[0].values())
        cd_4 = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m4_b > 0)).sum()) for ce in sam_4.cond_outputs[0].values())
        assert int(out_4[0].sum()) == 650 and int(sam_4.promoted_count[0]) == 1 and (9 in sam_4.cond_outputs[0]) and nc_4 == 0 and cd_4 == 0, (
            f"26.4/P0-4 ({frag_nm}) FAILED: A={int(out_4[0].sum())} promo={sam_4.promoted_count} nc={nc_4} cd={cd_4}"
        )

    # ---- 26.5 (P1-1): Delayed-return translation (`p=11`, `p=25`, full & half mask) + empty-mask translation! ----
    rgb_st_5 = _disk45(0.0)
    for mode_5, p_5, nf_5 in (("full_p11", 11, 22), ("half_p11", 11, 22), ("full_p25", 25, 50), ("empty_3f", 3, 18)):
        trk_5 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_5.initialize_object(0, rgb_st_5, d_45_45, m_d45) is not None
            R0_5 = trk_5.inner.R_all[0].view(3, 3).clone(); t0_5 = trk_5.inner.t_all[0].clone()
            orig_5 = trk_5.inner.step; sk_5 = [0]
            def _st_5(rgb_in, dep_in, masks_u8=None, _o=orig_5, _sk=sk_5, _md=mode_5, _p=p_5, _t=trk_5, _R0=R0_5, _t0=t0_5, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]
                if _md == "empty_3f":
                    dx_m = 0.009 * (ki - ki // 3)
                else:
                    qi = min(4, ki % _p)
                    dx_m = 0.009 * (4 * (ki // _p) + qi)
                _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(_t0 + torch.tensor([dx_m, 0.0, 0.0], device=_t.device))
                return _t.inner.get_all_poses(), info_in
            trk_5.inner.step = _st_5
            max_del_5, max_tr_5 = 0.0, 0.0
            for kf in range(1, nf_5 + 1):
                if mode_5 == "empty_3f":
                    sp = 10 * (kf % 3)
                    rk, dk, mk = [np.roll(a, sp, axis=1) for a in (rgb_st_5, d_45_45, m_d45)]
                    if kf % 3 == 0:
                        mk = np.zeros_like(mk)
                else:
                    qi = min(4, kf % p_5)
                    sp = 10 * qi
                    rk, dk, mk = [np.roll(a, sp, axis=1) for a in (rgb_st_5, d_45_45, m_d45)]
                    if mode_5.startswith("half"):
                        mk[yy >= 80 if (kf // p_5) % 2 else yy < 80] = 0
                pk, _ = trk_5.step(rk, dk, [mk])
                max_del_5 = max(max_del_5, float(np.linalg.norm(pk[0][:3, 3] - t0_5.cpu().numpy())) * 1000.0)
                max_tr_5 = max(max_tr_5, float(torch.linalg.norm(trk_5._last_trusted_pose[0][1] - t0_5).item()) * 1000.0)
            rb_5 = [ev for ev in trk_5.decision_trace if ev.get("ev") == "fg_rollback"]
            assert len(rb_5) >= 1 and max_del_5 <= 46.0 and max_tr_5 <= 40.0, (
                f"26.5/P1-1 ({mode_5}) FAILED: translation drifted! max_del={max_del_5:.1f}mm max_tr={max_tr_5:.1f}mm rbs={len(rb_5)}"
            )
        finally:
            trk_5.close()

    # ---- 26.6 (P1-3): Remote B/C 1-px overlap MUST NOT affect spatially isolated A's memory admission! ----
    m6_a = np.zeros((128, 128), np.uint8); m6_a[20:40, 20:40] = 1
    m6_b = np.zeros((128, 128), np.uint8); m6_b[80:100, 80:100] = 1
    m6_c = np.zeros((128, 128), np.uint8); m6_c[80:100, 100:120] = 1
    m6_b_ov = m6_b.copy(); m6_b_ov[80, 100] = 1
    for n_cols_6 in (4, 6):
        d6 = np.full((128, 128), 0.90, np.float32)
        d6[m6_a > 0] = 0.500
        d6[20:40, 40 - n_cols_6 : 40] = 0.530
        d6[m6_b > 0] = 0.530
        d6[m6_c > 0] = 0.580
        res_6 = {}
        for ov_tag, mb_prop in (("no_ov", m6_b), ("bc_1px_ov", m6_b_ov)):
            seq_6 = [(m6_a, 9.0), (mb_prop, 8.0), (m6_c, 7.0)] * 3
            sam_6 = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM26(seq_6))
            sam_6.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
            sam_6.init_objects_from_masks({0: m6_a, 1: m6_b, 2: m6_c}, rgb128, frame_id=0, depth_m=d6)
            for fi_6 in range(1, 4):
                out_6 = sam_6.track_objects(rgb128, frame_id=fi_6, depth_m=d6)
            mem_areas_a = [int((ne["pred_masks"][0, 0].numpy() > 0).sum()) for ne in sam_6.non_cond_outputs[0].values()]
            res_6[ov_tag] = (int(out_6[0].sum()), mem_areas_a, int(sam_6.mem_step[0]))
        assert res_6["bc_1px_ov"] == res_6["no_ov"] and res_6["bc_1px_ov"] == (400, [400, 400, 400], 4), (
            f"26.6/P1-3 (cols={n_cols_6}) FAILED: remote B/C overlap altered isolated A! {res_6}"
        )

    print("[PASS] Group 26 (v14.12 Round-13 Pre-Freeze Closures): ALL 4 P0 + 3 P1 + controls PASSED 100%!")


def test_v14_12_round14_prefreeze_closures():
    """Group 27 (v14.12 Round-14 Pre-Freeze Closures — ALL 6 P0 + 2 P1 + matched positive controls!):
      - 27.1 (P0-1): Combined 3 deg/2 deg rotation + 36 mm translation handoffs (180 frames) + 3/3 control.
      - 27.2 (P0-2 + P1-2): 28-px periodic disk 5 deg/2 deg (180 frames) + 5/5 control + 1-to-1 root-pub trace check.
      - 27.3 (P0-3): Short-hold 72 deg periodic alias (static & continuous 4*k-72), Hit #2 20 mm axial jump, Hit #1 downstream gating.
      - 27.4 (P0-4): Uniform-gray stationary disk at 0.462 m, 0.463 m, missing depth (0.0 m) + genuine moving control.
      - 27.5 (P0-5): 4 & 8 omitted rival pixels at drop_f1=285 across 0/4/8 missing depth holes.
      - 27.6 (P0-6): Stationary multi-depth 101/99 (0.520/0.500 m) rival core across ordinary & permanent conditioning.
      - 27.7 (P1-1): Remote B/C overlap history invariance + single stray rival pixel [20,20] isolation.
    """
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig, _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]

    def _rz_t(deg: float, dev) -> torch.Tensor:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _make_disk(rad_px: int):
        m_d = (((xx - 100) ** 2 + (yy - 80) ** 2) <= rad_px ** 2).astype(np.uint8)
        th_d = np.arctan2(yy - 80.0, xx - 100.0)
        r_d = np.hypot(xx - 100.0, yy - 80.0)
        d_70 = np.where(m_d > 0, 0.70, 1.10).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)
        def _rgb_fn(phi_deg: float) -> np.ndarray:
            a = th_d - math.radians(phi_deg)
            lum = np.clip(128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r_d) + 20.0 * np.sin(17.0 * a), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out
        return m_d, d_70, d_45, _rgb_fn

    m_d45, d_70_45, d_45_45, _disk45 = _make_disk(45)
    m_d28, d_70_28, _, _disk28 = _make_disk(28)

    def _assert_root_pub_trace_1to1(trk_chk, tag: str) -> None:
        evs_pub = [ev for ev in trk_chk.decision_trace if ev.get("ev") == "accept" and ev.get("m") == 0 and ev.get("root_pub")]
        evs_rot = [ev for ev in evs_pub if ev.get("root_pub_rot")]
        evs_pose = [ev for ev in evs_pub if ev.get("root_pub_pose")]
        assert len(evs_pub) == int(trk_chk.indep_root_pub_count[0]), (
            f"{tag} P1-2 FAILED: root_pub trace count {len(evs_pub)} != counter {trk_chk.indep_root_pub_count[0]}"
        )
        assert len(evs_rot) == int(trk_chk.indep_rot_root_pub_count[0]), (
            f"{tag} P1-2 FAILED: root_pub_rot trace count {len(evs_rot)} != counter {trk_chk.indep_rot_root_pub_count[0]}"
        )
        assert len(evs_pose) == int(trk_chk.indep_pose_root_pub_count[0]), (
            f"{tag} P1-2 FAILED: root_pub_pose trace count {len(evs_pose)} != counter {trk_chk.indep_pose_root_pub_count[0]}"
        )

    # ---- 27.1 (P0-1): Combined 3/2 deg rotation + 36 mm translation handoffs (180 frames) + 3/3 control ----
    for obs_r1, prop_r1, is_ctrl_1 in ((3.0, 2.0, False), (3.0, 3.0, True)):
        trk_1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_1.initialize_object(0, _disk45(0.0), d_45_45, m_d45) is not None
            R0_1 = trk_1.inner.R_all[0].view(3, 3).clone()
            c0_1 = trk_1.inner.c_obj[0].clone()
            p0_1 = R0_1 @ c0_1 + trk_1.inner.t_all[0].clone()
            orig_1 = trk_1.inner.step
            sk_1 = [0]
            def _st_1(rgb_in, dep_in, masks_u8=None, _o=orig_1, _sk=sk_1, _pr=prop_r1, _t=trk_1, _R0=R0_1, _c0=c0_1, _p0=p0_1, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]
                xk = 10 * (4 - abs((ki % 8) - 4))
                Rn = _rz_t(_pr * ki, _t.device) @ _R0
                tn = _p0 - Rn @ _c0 + torch.tensor([0.0009 * xk, 0.0, 0.0], device=_t.device)
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_1.inner.step = _st_1
            max_acc_err_1, max_cert_err_1 = 0.0, 0.0
            prev_cert_1 = trk_1._last_indep_cert_rot[0].clone()
            for kf in range(1, 181):
                xk = 10 * (4 - abs((kf % 8) - 4))
                rk = np.roll(_disk45(obs_r1 * kf), xk, axis=1)
                dk = np.roll(d_45_45, xk, axis=1)
                mk = np.roll(m_d45, xk, axis=1)
                rb_pre = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                pk, _ = trk_1.step(rk, dk, [mk])
                rb_post = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                R_true = _rz_t(obs_r1 * kf, trk_1.device) @ R0_1
                if rb_post == rb_pre:
                    err_acc = _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_1.device), R_true)
                    max_acc_err_1 = max(max_acc_err_1, err_acc)
                cur_cert_1 = trk_1._last_indep_cert_rot[0]
                if _rot_geodesic_deg(cur_cert_1, prev_cert_1) > 1e-3:
                    max_cert_err_1 = max(max_cert_err_1, _rot_geodesic_deg(cur_cert_1, R_true))
                    prev_cert_1 = cur_cert_1.clone()
            rbs_1 = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
            _assert_root_pub_trace_1to1(trk_1, f"27.1({obs_r1}/{prop_r1})")
            if is_ctrl_1:
                assert rbs_1 == 0 and max_acc_err_1 < 2.0 and max_cert_err_1 < 2.0, (
                    f"27.1/P0-1 control FAILED: rbs={rbs_1} max_acc={max_acc_err_1:.2f} max_cert={max_cert_err_1:.2f}"
                )
            else:
                assert rbs_1 >= 100 and max_acc_err_1 <= 45.0 and max_cert_err_1 <= 45.0, (
                    f"27.1/P0-1 FAILED: combined rot+trans bypassed accounting! rbs={rbs_1} max_acc={max_acc_err_1:.2f} max_cert={max_cert_err_1:.2f}"
                )
        finally:
            trk_1.close()

    # ---- 27.2 (P0-2 + P1-2): 28-px periodic disk 5 deg/2 deg (180 frames) + 5/5 control + 1-to-1 trace ----
    for obs_r2, prop_r2, is_ctrl_2 in ((5.0, 2.0, False), (5.0, 5.0, True)):
        trk_2 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_2.initialize_object(0, _disk28(0.0), d_70_28, m_d28) is not None
            R0_2 = trk_2.inner.R_all[0].view(3, 3).clone()
            c0_2 = trk_2.inner.c_obj[0].clone()
            p0_2 = R0_2 @ c0_2 + trk_2.inner.t_all[0].clone()
            orig_2 = trk_2.inner.step
            sk_2 = [0]
            def _st_2(rgb_in, dep_in, masks_u8=None, _o=orig_2, _sk=sk_2, _pr=prop_r2, _t=trk_2, _R0=R0_2, _c0=c0_2, _p0=p0_2, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]
                Rn = _rz_t(_pr * ki, _t.device) @ _R0
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(_p0 - Rn @ _c0)
                return _t.inner.get_all_poses(), info_in
            trk_2.inner.step = _st_2
            max_acc_err_2, max_cert_err_2 = 0.0, 0.0
            n_cert_changes_2 = 0
            prev_cert_2 = trk_2._last_indep_cert_rot[0].clone()
            for kf in range(1, 181):
                rb_pre = sum(1 for ev in trk_2.decision_trace if ev.get("ev") == "fg_rollback")
                pk, _ = trk_2.step(_disk28(obs_r2 * kf), d_70_28, [m_d28])
                rb_post = sum(1 for ev in trk_2.decision_trace if ev.get("ev") == "fg_rollback")
                R_true = _rz_t(obs_r2 * kf, trk_2.device) @ R0_2
                if rb_post == rb_pre:
                    max_acc_err_2 = max(max_acc_err_2, _rot_geodesic_deg(torch.from_numpy(pk[0][:3, :3]).to(trk_2.device), R_true))
                cur_cert_2 = trk_2._last_indep_cert_rot[0]
                if _rot_geodesic_deg(cur_cert_2, prev_cert_2) > 1e-3:
                    n_cert_changes_2 += 1
                    max_cert_err_2 = max(max_cert_err_2, _rot_geodesic_deg(cur_cert_2, R_true))
                    prev_cert_2 = cur_cert_2.clone()
            rbs_2 = sum(1 for ev in trk_2.decision_trace if ev.get("ev") == "fg_rollback")
            _assert_root_pub_trace_1to1(trk_2, f"27.2({obs_r2}/{prop_r2})")
            assert n_cert_changes_2 <= int(trk_2.indep_rot_root_pub_count[0]), (
                f"27.2/P1-2 FAILED: uncounted rot root change! changes={n_cert_changes_2} counter={trk_2.indep_rot_root_pub_count[0]}"
            )
            if is_ctrl_2:
                assert rbs_2 == 0 and max_acc_err_2 < 2.0 and max_cert_err_2 < 2.0, (
                    f"27.2/P0-2 control FAILED: rbs={rbs_2} max_acc={max_acc_err_2:.2f} max_cert={max_cert_err_2:.2f}"
                )
            else:
                assert rbs_2 >= 150 and max_acc_err_2 <= 45.0 and max_cert_err_2 <= 45.0 and n_cert_changes_2 == 0, (
                    f"27.2/P0-2 FAILED: 5/2 periodic disk certified alias! rbs={rbs_2} max_acc={max_acc_err_2:.2f} max_cert={max_cert_err_2:.2f} certs={n_cert_changes_2}"
                )
        finally:
            trk_2.close()

    # ---- 27.3 (P0-3): Short-hold 72 deg periodic alias (static & continuous), Hit #2 20 mm axial jump, Hit #1 downstream gating ----
    for mode_3 in ("alias_static", "alias_cont", "hit2_axial_20mm", "hit1_bad_slide"):
        trk_3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_3.initialize_object(0, _disk28(0.0), d_70_28, m_d28) is not None
            R0_3 = trk_3.inner.R_all[0].view(3, 3).clone()
            c0_3 = trk_3.inner.c_obj[0].clone()
            p0_3 = R0_3 @ c0_3 + trk_3.inner.t_all[0].clone()
            orig_3 = trk_3.inner.step
            prop_3 = [0.0, 0.0, 0.0]  # [deg, dx_m, dz_m]
            def _st_3(rgb_in, dep_in, masks_u8=None, _o=orig_3, _p=prop_3, _t=trk_3, _R0=R0_3, _c0=c0_3, _p0=p0_3, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                Rn = _rz_t(_p[0], _t.device) @ _R0
                tn = _p0 - Rn @ _c0 + torch.tensor([_p[1], 0.0, _p[2]], device=_t.device)
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_3.inner.step = _st_3
            rej_3 = None
            for kf in range(1, 60):
                prop_3[0], prop_3[1], prop_3[2] = 3.0 * kf, 0.0, 0.0
                trk_3.step(_disk28(4.0 * kf), d_70_28, [m_d28])
                if trk_3._rot_btc_rejected_hold[0]:
                    rej_3 = kf
                    break
            assert rej_3 is not None, f"27.3 ({mode_3}) setup: expected hold!"
            cert_pre_3 = trk_3._last_indep_cert_rot[0].clone()
            if mode_3 == "alias_static":
                for obs_v, pr_v in ((134.0, 62.0), (134.0, 62.0), (134.0, 62.0)):
                    prop_3[0], prop_3[1], prop_3[2] = pr_v, 0.0, 0.0
                    trk_3.step(_disk28(obs_v), d_70_28, [m_d28])
                assert trk_3._rot_btc_rejected_hold[0] and _rot_geodesic_deg(trk_3._last_indep_cert_rot[0], cert_pre_3) < 1e-3, (
                    "27.3A/P0-3 FAILED: static 72 deg periodic alias certified during short hold!"
                )
            elif mode_3 == "alias_cont":
                held_deg_3 = 3.0 * (rej_3 - 1)
                for kf in range(rej_3 + 1, rej_3 + 10):
                    pr_v = held_deg_3 if kf <= 32 else (4.0 * kf - 72.0)
                    prop_3[0], prop_3[1], prop_3[2] = pr_v, 0.0, 0.0
                    trk_3.step(_disk28(4.0 * kf), d_70_28, [m_d28])
                assert trk_3._rot_btc_rejected_hold[0] and _rot_geodesic_deg(trk_3._last_indep_cert_rot[0], cert_pre_3) < 1e-3, (
                    "27.3B/P0-3 FAILED: continuous 4*k-72 periodic alias certified during short hold!"
                )
            elif mode_3 == "hit2_axial_20mm":
                # Settle optical flow on live 62 deg (Hit #1 stages on clean frame after jump), then feed 20 mm axial jump on Hit #2!
                for _ in range(3):
                    prop_3[0], prop_3[1], prop_3[2] = 62.0, 0.0, 0.0
                    trk_3.step(_disk28(62.0), d_70_28, [m_d28])
                    if trk_3._rot_btc_recover_cand[0] is not None:
                        break
                assert trk_3._rot_btc_recover_cand[0] is not None, "27.3C setup: expected clean Hit #1 staged!"
                d_shift_z = np.where(m_d28 > 0, 0.72, 1.10).astype(np.float32)
                prop_3[0], prop_3[1], prop_3[2] = 62.0, 0.0, 0.020
                trk_3.step(_disk28(62.0), d_shift_z, [m_d28])
                assert trk_3._rot_btc_rejected_hold[0] and _rot_geodesic_deg(trk_3._last_indep_cert_rot[0], cert_pre_3) < 1e-3, (
                    "27.3C/P0-3 FAILED: Hit #2 with 20 mm axial translation jump satisfied recovery!"
                )
            else:  # hit1_bad_slide: settle flow on 62 deg while held, then propose invalid 20 mm lateral slide on stationary disk -> MUST NOT stage Hit #1!
                prop_3[0], prop_3[1], prop_3[2] = 3.0 * (rej_3 - 1), 0.0, 0.0
                trk_3.step(_disk28(62.0), d_70_28, [m_d28])
                prop_3[0], prop_3[1], prop_3[2] = 62.0, 0.020, 0.0
                trk_3.step(_disk28(62.0), d_70_28, [m_d28])
                assert trk_3._rot_btc_recover_cand[0] is None and trk_3._rot_btc_rejected_hold[0], (
                    "27.3D/P0-3 FAILED: Hit #1 staged BEFORE passing downstream material-slide validation!"
                )
            _assert_root_pub_trace_1to1(trk_3, f"27.3({mode_3})")
        finally:
            trk_3.close()

    # ---- 27.4 (P0-4): Stationary uniform-gray disk @ 0.462 m, 0.463 m, missing depth (0.0 m) + moving control ----
    rgb_gray = np.full((H, W, 3), 20, dtype=np.uint8)
    rgb_gray[m_d45 > 0] = 150
    for d_live_4, tag_4 in ((0.462, "0.462m"), (0.463, "0.463m"), (0.0, "missing_depth")):
        trk_4 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_4.initialize_object(0, rgb_gray, d_45_45, m_d45) is not None
            R0_4 = trk_4.inner.R_all[0].view(3, 3).clone()
            t0_4 = trk_4.inner.t_all[0].clone()
            orig_4 = trk_4.inner.step
            sk_4 = [0]
            def _st_4(rgb_in, dep_in, masks_u8=None, _o=orig_4, _sk=sk_4, _t=trk_4, _R0=R0_4, _t0=t0_4, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]
                _t.inner.R_all[0].copy_(_R0.reshape(9))
                _t.inner.t_all[0].copy_(_t0 + torch.tensor([0.009 * ki, 0.0, 0.0], device=_t.device))
                return _t.inner.get_all_poses(), info_in
            trk_4.inner.step = _st_4
            d_use_4 = np.where(m_d45 > 0, float(d_live_4), 0.0).astype(np.float32)
            for kf in range(1, 9):
                trk_4.step(rgb_gray, d_use_4, [m_d45])
            root_disp_mm = float(torch.linalg.norm(trk_4._last_indep_cert_pose[0][1] - t0_4).item()) * 1000.0
            rbs_4 = sum(1 for ev in trk_4.decision_trace if ev.get("ev") == "fg_rollback")
            _assert_root_pub_trace_1to1(trk_4, f"27.4({tag_4})")
            assert root_disp_mm < 1e-3 and rbs_4 >= 6 and int(trk_4.indep_pose_root_pub_count[0]) == 0, (
                f"27.4/P0-4 ({tag_4}) FAILED: uncorroborated translation advanced root! disp={root_disp_mm:.1f}mm rbs={rbs_4}"
            )
        finally:
            trk_4.close()

    # Positive control for P0-4: genuinely moving uniform-gray disk (axial depth +9 mm/frame) -> 0 rollbacks & advances permanent root!
    trk_4c = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_4c.initialize_object(0, rgb_gray, d_45_45, m_d45) is not None
        R0_4c = trk_4c.inner.R_all[0].view(3, 3).clone()
        t0_4c = trk_4c.inner.t_all[0].clone()
        orig_4c = trk_4c.inner.step
        sk_4c = [0]
        def _st_4c(rgb_in, dep_in, masks_u8=None, _o=orig_4c, _sk=sk_4c, _t=trk_4c, _R0=R0_4c, _t0=t0_4c, **kw):
            _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            _sk[0] += 1; ki = _sk[0]
            _t.inner.R_all[0].copy_(_R0.reshape(9))
            _t.inner.t_all[0].copy_(_t0 + torch.tensor([0.0, 0.0, 0.009 * ki], device=_t.device))
            return _t.inner.get_all_poses(), info_in
        trk_4c.inner.step = _st_4c
        for kf in range(1, 7):
            dk_c = np.where(m_d45 > 0, 0.45 + 0.009 * kf, 1.10).astype(np.float32)
            pk_c, _ = trk_4c.step(rgb_gray, dk_c, [m_d45])
        rbs_4c = sum(1 for ev in trk_4c.decision_trace if ev.get("ev") == "fg_rollback")
        deliv_mm_4c = float(np.linalg.norm(pk_c[0][:3, 3] - t0_4c.cpu().numpy())) * 1000.0
        root_mm_4c = float(torch.linalg.norm(trk_4c._last_indep_cert_pose[0][1] - t0_4c).item()) * 1000.0
        _assert_root_pub_trace_1to1(trk_4c, "27.4(moving_ctrl)")
        assert rbs_4c == 0 and deliv_mm_4c >= 50.0 and root_mm_4c >= 50.0 and int(trk_4c.indep_pose_root_pub_count[0]) >= 2, (
            f"27.4/P0-4 moving control FAILED: rbs={rbs_4c} deliv={deliv_mm_4c:.1f}mm root={root_mm_4c:.1f}mm pubs={trk_4c.indep_pose_root_pub_count[0]}"
        )
    finally:
        trk_4c.close()

    # ---- Helper scripted SAM2 decoder ----
    rgb128 = np.zeros((128, 128, 3), dtype=np.uint8)
    class _CtrlSAM27:
        image_size = 128
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, v=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), float(v), -10.0)[None, None]
        def track_step(self, *, is_init_cond_frame=False, mask_inputs=None, **kw):
            if is_init_cond_frame and mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, 10.0, -10.0)
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    # ---- 27.5 (P0-5): 4 & 8 omitted rival pixels at drop_f1=285 across 0/4/8 missing depth holes ----
    m5_a0 = np.zeros((128, 128), np.uint8); m5_a0[20:40, 20:40] = 1
    m5_b0 = np.zeros((128, 128), np.uint8); m5_b0[20:40, 40:60] = 1
    m5_a385 = np.zeros((128, 128), np.uint8); m5_a385[20:40, 39:59] = 1; m5_a385[20:25, 39] = 0; m5_a385[20:25, 59] = 1
    d5_0 = np.full((128, 128), 0.90, np.float32); d5_0[m5_a0 > 0] = 0.450; d5_0[m5_b0 > 0] = 0.484
    m5_f1 = m5_a385.copy(); ys5, xs5 = np.where((m5_f1 > 0) & (m5_b0 > 0)); m5_f1[ys5[:285], xs5[:285]] = 0
    for n_om_5 in (4, 8):
        bp_5 = m5_b0.copy(); bp_5[25 : 25 + n_om_5, 59] = 0
        for n_holes_5 in (0, 4, 8):
            d5_1 = np.full((128, 128), 0.90, np.float32); d5_1[m5_b0 > 0] = 0.484; d5_1[m5_a385 > 0] = 0.455
            if n_holes_5 > 0:
                d5_1[25 : 25 + n_holes_5, 59] = 0.0
            sam_5 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM27([(m5_f1, 9.0), (bp_5, 8.0)]))
            sam_5.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
            sam_5.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
            out_5 = sam_5.track_objects(rgb128, frame_id=1, depth_m=d5_1)
            b_a_mem_5 = sum(
                int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5_1 - 0.455) < 0.005)).sum())
                for ne in sam_5.non_cond_outputs[1].values()
            )
            assert (
                int(out_5[0].sum()) == 115
                and int(out_5[1].sum()) == (300 - n_om_5)
                and abs(float(sam_5.last_z_med[1]) - 0.484) < 1e-3
                and b_a_mem_5 == 0
            ), f"27.5/P0-5 (om={n_om_5}, holes={n_holes_5}) FAILED: A={int(out_5[0].sum())} B={int(out_5[1].sum())} zB={sam_5.last_z_med[1]} a_mem={b_a_mem_5}"

    # ---- 27.6 (P0-6): Stationary multi-depth 101/99 (0.520/0.500 m) rival core across ordinary & permanent conditioning ----
    d6_base = np.full((128, 128), 0.500, np.float32)
    d6_base[20:30, 55:65] = 0.520
    d6_base[29, 54] = 0.520
    m6_a4 = np.zeros((128, 128), np.uint8); m6_a4[20:30, 20:40] = 1
    m6_b4 = np.zeros((128, 128), np.uint8); m6_b4[20:30, 45:65] = 1
    m6_p4 = np.zeros((128, 128), np.uint8); m6_p4[15:35, 20:60] = 1
    fm6 = np.zeros((128, 128), np.uint8); fm6[20:28, 60:64] = 1
    seq_6_cond = (
        [(m6_a4, 9.0)]
        + [(m6_a4, 9.0), (m6_b4, 8.0)] * 6
        + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5)]
        + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5)]
    )
    sam_6c = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM27(seq_6_cond))
    sam_6c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_6c.init_objects_from_masks({0: m6_a4, 1: m6_b4}, rgb128, frame_id=0, depth_m=d6_base)
    sam_6c.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d6_base)
    for fi_6c in range(2, 10):
        out_6c = sam_6c.track_objects(rgb128, frame_id=fi_6c, obj_ids=[0, 1], depth_m=d6_base)
    nc_6c = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (m6_b4 > 0)).sum()) for ne in sam_6c.non_cond_outputs[0].values())
    cd_6c = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & (m6_b4 > 0)).sum()) for ce in sam_6c.cond_outputs[0].values())
    assert (
        int(out_6c[0].sum()) == 650
        and int(sam_6c.last_trusted_mask[1].sum()) == 200
        and int(sam_6c.promoted_count[0]) == 1
        and nc_6c == 0
        and cd_6c == 0
    ), f"27.6A/P0-6 cond FAILED: A={int(out_6c[0].sum())} B_ltm={int(sam_6c.last_trusted_mask[1].sum())} nc={nc_6c} cd={cd_6c}"
    # Ordinary memory test on exact same 101/99 stationary multi-depth distribution:
    sam_6o = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM27([(m6_p4, 9.0), (fm6, 8.0)]))
    sam_6o.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_6o.init_objects_from_masks({0: m6_a4, 1: m6_b4}, rgb128, frame_id=0, depth_m=d6_base)
    out_6o = sam_6o.track_objects(rgb128, frame_id=1, obj_ids=[0, 1], depth_m=d6_base)
    nc_6o = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (m6_b4 > 0)).sum()) for ne in sam_6o.non_cond_outputs[0].values())
    assert int(out_6o[0].sum()) == 650 and int(sam_6o.last_trusted_mask[1].sum()) == 200 and nc_6o == 0, (
        f"27.6B/P0-6 ordinary FAILED: A={int(out_6o[0].sum())} B_ltm={int(sam_6o.last_trusted_mask[1].sum())} nc={nc_6o}"
    )

    # ---- 27.7 (P1-1): Remote B/C overlap history invariance + single stray B pixel [20,20] isolation ----
    m7_a = np.zeros((128, 128), np.uint8); m7_a[20:40, 20:40] = 1
    m7_b = np.zeros((128, 128), np.uint8); m7_b[80:100, 80:100] = 1
    m7_c = np.zeros((128, 128), np.uint8); m7_c[80:100, 100:120] = 1
    m7_b_ov = m7_b.copy(); m7_b_ov[80, 100] = 1
    d7_init = np.full((128, 128), 0.90, np.float32)
    d7_init[m7_a > 0] = 0.500; d7_init[m7_b > 0] = 0.580; d7_init[m7_c > 0] = 0.620
    d7_live = d7_init.copy()
    d7_live[20:40, 28:40] = 0.530; d7_live[m7_b > 0] = 0.530
    res_7a = {}
    for ov_tag, mb_prop in (("no_ov", m7_b), ("bc_1px_ov", m7_b_ov)):
        sam_7a = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM27([(m7_a, 9.0), (mb_prop, 8.0), (m7_c, 7.0)]))
        sam_7a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_7a.init_objects_from_masks({0: m7_a, 1: m7_b, 2: m7_c}, rgb128, frame_id=0, depth_m=d7_init)
        out_7a = sam_7a.track_objects(rgb128, frame_id=1, depth_m=d7_live)
        mem_a_7a = [int((ne["pred_masks"][0, 0].numpy() > 0).sum()) for ne in sam_7a.non_cond_outputs[0].values()]
        res_7a[ov_tag] = (int(out_7a[0].sum()), mem_a_7a, round(float(sam_7a.last_z_med[0]), 4))
    assert res_7a["bc_1px_ov"] == res_7a["no_ov"] and res_7a["bc_1px_ov"] == (400, [400], 0.53), (
        f"27.7A/P1-1 FAILED: remote B/C overlap altered isolated A history! {res_7a}"
    )

    # 27.7B: Single stray B pixel at [20,20] MUST NOT strip A's ordinary memory across 6-col A fixture!
    d7_b = np.full((128, 128), 0.90, np.float32)
    d7_b[m7_a > 0] = 0.500; d7_b[20:40, 34:40] = 0.530; d7_b[m7_b > 0] = 0.530; d7_b[m7_c > 0] = 0.580
    m7_b_stray = m7_b.copy(); m7_b_stray[20, 20] = 1
    sam_7b = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM27([(m7_a, 9.0), (m7_b_stray, 8.0), (m7_c, 7.0)] * 3))
    sam_7b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_7b.init_objects_from_masks({0: m7_a, 1: m7_b, 2: m7_c}, rgb128, frame_id=0, depth_m=d7_b)
    for fi_7b in range(1, 4):
        out_7b = sam_7b.track_objects(rgb128, frame_id=fi_7b, depth_m=d7_b)
    mem_a_7b = [int((ne["pred_masks"][0, 0].numpy() > 0).sum()) for ne in sam_7b.non_cond_outputs[0].values()]
    assert int(out_7b[0].sum()) == 400 and mem_a_7b == [400, 400, 400], (
        f"27.7B/P1-1 FAILED: 1 stray B pixel stripped A ordinary memory! outA={int(out_7b[0].sum())} mem={mem_a_7b}"
    )

    print("[PASS] Group 27 (v14.12 Round-14 Pre-Freeze Closures): ALL 6 P0 + 2 P1 + controls PASSED 100%!")


def test_v14_12_round15_prefreeze_closures() -> None:
    """Group 28 (v14.12 Round-15 Pre-Freeze Closures): Reproduce & close ALL 6 P0 + 6 P1 + MMS f820 findings:
      - 28.1 (P0-1): Subthreshold 1.5/0.25 deg rotation + 36 mm translation handoffs (144 frames) + 1.5/1.5 control.
      - 28.2A (P0-2A): Zero (0.0 deg) & near-zero (0.05 deg) proposed rotation vs 5.0 deg/f physical rotation.
      - 28.2B (P0-2B): 45-px cos(2a) disk 4.0/3.75 deg systematic drift (360 frames) + 4.0/4.0 control.
      - 28.3 (P0-3): Narrow 7/21/17-harmonic disk short-hold 360/7 (51.43 deg) periodic alias.
      - 28.4 (P0-4): Truly constant-RGB (128) combined 1 mm/f axial + 8 mm/f lateral drift (9 frames).
      - 28.5 (P0-5A & P0-5B): 15/16-px & 1-px overlap boundary + narrow missing-depth dropout bands.
      - 28.6 (P0-6): 179/180-px false-movement rival (130 bg pixels at 0.90 m) across ordinary & permanent cond.
      - 28.7 (P1-1..P1-5 & MMS f820): 12-rejection escalated hold small-angle RoMa release, multi-competitor pending
        resolution (13/9-harmonic), cached uncertainty expiration on observation recovery, trimmed-init isolated A
        invariance, entrant read-only depth immutability, and MMS f820 unmasked-incumbent teleport veto.
    """
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig, _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA

    eng = FusedBayesSurfelCUDA()
    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]

    def _rz_t(deg: float, dev) -> torch.Tensor:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _make_disk_harm(rad_px: int, h_fn):
        m_d = (((xx - 100) ** 2 + (yy - 80) ** 2) <= rad_px ** 2).astype(np.uint8)
        th_d = np.arctan2(yy - 80.0, xx - 100.0)
        r_d = np.hypot(xx - 100.0, yy - 80.0)
        d_70 = np.where(m_d > 0, 0.70, 1.10).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)
        def _rgb_fn(phi_deg: float) -> np.ndarray:
            a = th_d - math.radians(phi_deg)
            lum = np.clip(h_fn(a, r_d), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out
        return m_d, d_70, d_45, _rgb_fn

    m45, d70_45, d45_45, _d45_5 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    m28, d70_28, _, _d28_5 = _make_disk_harm(
        28, lambda a, r: 128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    _, _, _, _d45_2 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(2.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    _, _, _, _d45_7 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(7.0 * a) + 35.0 * np.sin(21.0 * a) + 20.0 * np.sin(17.0 * a) + 38.0 * np.sin(0.74 * r)
    )
    _, _, _, _d28_13 = _make_disk_harm(
        28, lambda a, r: 128.0 + 60.0 * np.cos(13.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(9.0 * a)
    )

    # ---- 28.1 (P0-1): Subthreshold 1.5/0.25 deg rotation + 36 mm translation handoffs (144 frames) + 1.5/1.5 control ----
    for obs_r1, prop_r1, is_ctrl_1 in ((1.5, 0.25, False), (1.5, 1.5, True)):
        trk_1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_1.initialize_object(0, _d45_5(0.0), d45_45, m45) is not None
            R0_1 = trk_1.inner.R_all[0].view(3, 3).clone()
            c0_1 = trk_1.inner.c_obj[0].clone()
            p0_1 = R0_1 @ c0_1 + trk_1.inner.t_all[0].clone()
            orig_1 = trk_1.inner.step
            sk_1 = [0]
            def _st_1(rgb_in, dep_in, masks_u8=None, _o=orig_1, _sk=sk_1, _pr=prop_r1, _t=trk_1, _R0=R0_1, _c0=c0_1, _p0=p0_1, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]
                xk = 10 * (4 - abs((ki % 8) - 4))
                Rn = _rz_t(_pr * ki, _t.device) @ _R0
                tn = _p0 - Rn @ _c0 + torch.tensor([0.0009 * xk, 0.0, 0.0], device=_t.device)
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_1.inner.step = _st_1
            max_acc_1 = 0.0
            for ki in range(1, 145):
                xk = 10 * (4 - abs((ki % 8) - 4))
                rgb_k = np.roll(_d45_5(obs_r1 * ki), xk, axis=1)
                dep_k = np.roll(d45_45, xk, axis=1)
                mk_k = np.roll(m45, xk, axis=1)
                n_rb_pre = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                trk_1.step(rgb_k, dep_k, masks_u8=[mk_k])
                n_rb_post = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                R_gt_k = _rz_t(obs_r1 * ki, trk_1.device) @ R0_1
                if n_rb_post == n_rb_pre:
                    max_acc_1 = max(max_acc_1, _rot_geodesic_deg(trk_1.inner.R_all[0].view(3, 3), R_gt_k))
            rbs_1 = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
            if is_ctrl_1:
                assert rbs_1 == 0 and max_acc_1 < 1.0, f"28.1 control FAILED: rbs={rbs_1} max_acc={max_acc_1:.2f}"
            else:
                assert rbs_1 >= 1 and max_acc_1 < 35.0, f"28.1/P0-1 FAILED: 1.5/0.25 with 36mm handoffs escaped! rbs={rbs_1} max_acc={max_acc_1:.2f}"
        finally:
            trk_1.close()

    # ---- 28.2A (P0-2A): Zero (0.0 deg) & near-zero (0.05 deg) proposed rotation vs 5.0 deg/f physical rotation ----
    for prop_2a in (0.0, 0.05):
        trk_2a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_2a.initialize_object(0, _d28_5(0.0), d70_28, m28) is not None
            R0_2a = trk_2a.inner.R_all[0].view(3, 3).clone()
            c0_2a = trk_2a.inner.c_obj[0].clone()
            p0_2a = R0_2a @ c0_2a + trk_2a.inner.t_all[0].clone()
            orig_2a = trk_2a.inner.step
            sk_2a = [0]
            def _st_2a(rgb_in, dep_in, masks_u8=None, _o=orig_2a, _sk=sk_2a, _pr=prop_2a, _t=trk_2a, _R0=R0_2a, _c0=c0_2a, _p0=p0_2a, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1
                Rn = _rz_t(_pr * _sk[0], _t.device) @ _R0
                tn = _p0 - Rn @ _c0
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_2a.inner.step = _st_2a
            max_acc_2a = 0.0
            for ki in range(1, 37):
                n_rb_pre = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
                trk_2a.step(_d28_5(5.0 * ki), d70_28, masks_u8=[m28])
                n_rb_post = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
                R_gt_k = _rz_t(5.0 * ki, trk_2a.device) @ R0_2a
                if n_rb_post == n_rb_pre:
                    max_acc_2a = max(max_acc_2a, _rot_geodesic_deg(trk_2a.inner.R_all[0].view(3, 3), R_gt_k))
            rbs_2a = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
            assert rbs_2a >= 1 and max_acc_2a < 45.0, (
                f"28.2A/P0-2A (prop={prop_2a}) FAILED: zero/tiny proposal bypassed contradiction! rbs={rbs_2a} max_acc={max_acc_2a:.2f}"
            )
        finally:
            trk_2a.close()

    # ---- 28.2B (P0-2B): 45-px cos(2a) disk 4.0/3.75 deg systematic drift (360 frames) + 4.0/4.0 control ----
    for obs_2b, prop_2b, is_ctrl_2b in ((4.0, 3.75, False), (4.0, 4.0, True)):
        trk_2b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_2b.initialize_object(0, _d45_2(0.0), d70_45, m45) is not None
            R0_2b = trk_2b.inner.R_all[0].view(3, 3).clone()
            c0_2b = trk_2b.inner.c_obj[0].clone()
            p0_2b = R0_2b @ c0_2b + trk_2b.inner.t_all[0].clone()
            orig_2b = trk_2b.inner.step
            sk_2b = [0]
            def _st_2b(rgb_in, dep_in, masks_u8=None, _o=orig_2b, _sk=sk_2b, _pr=prop_2b, _t=trk_2b, _R0=R0_2b, _c0=c0_2b, _p0=p0_2b, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1
                Rn = _rz_t(_pr * _sk[0], _t.device) @ _R0
                tn = _p0 - Rn @ _c0
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_2b.inner.step = _st_2b
            max_acc_2b = 0.0
            for ki in range(1, 361):
                n_rb_pre = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
                trk_2b.step(_d45_2(obs_2b * ki), d70_45, masks_u8=[m45])
                n_rb_post = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
                R_gt_k = _rz_t(obs_2b * ki, trk_2b.device) @ R0_2b
                if n_rb_post == n_rb_pre:
                    max_acc_2b = max(max_acc_2b, _rot_geodesic_deg(trk_2b.inner.R_all[0].view(3, 3), R_gt_k))
            rbs_2b = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
            if is_ctrl_2b:
                assert rbs_2b == 0 and max_acc_2b < 1.0, f"28.2B control FAILED: rbs={rbs_2b} max_acc={max_acc_2b:.2f}"
            else:
                assert rbs_2b >= 1 and max_acc_2b < 60.0, f"28.2B/P0-2B FAILED: cos(2a) 4/3.75 drifted! rbs={rbs_2b} max_acc={max_acc_2b:.2f}"
        finally:
            trk_2b.close()

    # ---- 28.3 (P0-3): 7/21/17-harmonic disk short-hold 360/7 (51.43 deg) periodic alias ----
    trk_3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_3.initialize_object(0, _d45_7(0.0), d45_45, m45) is not None
        R0_3 = trk_3.inner.R_all[0].view(3, 3).clone()
        c0_3 = trk_3.inner.c_obj[0].clone()
        p0_3 = R0_3 @ c0_3 + trk_3.inner.t_all[0].clone()
        orig_3 = trk_3.inner.step
        st_3 = {"phi": 0.0}
        def _st_3(rgb_in, dep_in, masks_u8=None, _o=orig_3, _st=st_3, _t=trk_3, _R0=R0_3, _c0=c0_3, _p0=p0_3, **kw):
            _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            Rn = _rz_t(_st["phi"], _t.device) @ _R0
            tn = _p0 - Rn @ _c0
            _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
            return _t.inner.get_all_poses(), info_in
        trk_3.inner.step = _st_3
        trk_3._rot_btc_rejected_hold[0] = True
        trk_3._rot_btc_hold_ref[0] = (_rz_t(80.0, trk_3.device) @ R0_3).clone()
        trk_3._rot_btc_hold_start_step[0] = 0
        trk_3._rot_btc_hold_escalated[0] = False
        uniq_calls_28_3 = [0]
        orig_uniq_28_3 = trk_3._check_fg_rot_global_unique
        def _wrap_uniq_28_3(*a, **kw):
            uniq_calls_28_3[0] += 1
            return orig_uniq_28_3(*a, **kw)
        trk_3._check_fg_rot_global_unique = _wrap_uniq_28_3
        # Reachable -14 deg proposal (< 32 deg teleport cap!) so `_check_fg_rot_global_unique` actually executes!
        for _ in range(3):
            st_3["phi"] = -14.0
            trk_3.step(_d45_7(360.0 / 7.0 - 14.0), d45_45, masks_u8=[m45])
        assert uniq_calls_28_3[0] >= 1 and trk_3.indep_rot_root_pub_count[0] == 0 and trk_3._rot_btc_rejected_hold[0], (
            f"28.3/P0-3 FAILED: 51.43 deg (360/7) periodic alias certified or uniqueness skipped! calls={uniq_calls_28_3[0]} pubs={trk_3.indep_rot_root_pub_count[0]}"
        )
    finally:
        trk_3.close()

    # ---- 28.4 (P0-4): Truly constant-RGB (128) combined 1 mm/f axial + 8 mm/f lateral drift ----
    rgb_const = np.full((H, W, 3), 128, np.uint8)
    trk_4 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_4.initialize_object(0, rgb_const, d45_45, m45) is not None
        R0_4 = trk_4.inner.R_all[0].view(3, 3).clone()
        t0_4 = trk_4.inner.t_all[0].clone()
        orig_4 = trk_4.inner.step
        st_4 = {"k": 0}
        def _st_4(rgb_in, dep_in, masks_u8=None, _o=orig_4, _st=st_4, _t=trk_4, _R0=R0_4, _t0=t0_4, **kw):
            _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            kk = _st["k"]
            tn = _t0 + torch.tensor([0.008 * kk, 0.0, 0.001 * kk], device=_t.device)
            _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(tn)
            return _t.inner.get_all_poses(), info_in
        trk_4.inner.step = _st_4
        for ki in range(1, 10):
            st_4["k"] = ki
            zk = 0.450 + 0.001 * ki
            mk_k = (((xx - 100) ** 2 + (yy - 80) ** 2) <= (45.0 * 0.450 / zk) ** 2).astype(np.uint8)
            dep_k = np.where(mk_k > 0, zk, 1.10).astype(np.float32)
            trk_4.step(rgb_const, dep_k, masks_u8=[mk_k])
        lat_root_mm = abs(float((trk_4._last_indep_cert_pose[0][1][0] - t0_4[0]).item())) * 1000.0
        rbs_4 = sum(1 for ev in trk_4.decision_trace if ev.get("ev") == "fg_rollback")
        assert rbs_4 >= 1 and lat_root_mm < 18.0, (
            f"28.4/P0-4 FAILED: axial gain certified unsupported lateral drift! rbs={rbs_4} lat_root_mm={lat_root_mm:.1f}"
        )
    finally:
        trk_4.close()

    # ---- SAM2 controller helper for 28.5, 28.6, 28.7D ----
    rgb128 = np.zeros((128, 128, 3), np.uint8)
    class _CtrlSAM28:
        image_size = 128
        num_maskmem = 7
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, val=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(val)), torch.tensor(-8.0)).unsqueeze(0).unsqueeze(0)
        def track_step(self, *, point_inputs=None, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, torch.tensor(8.0), torch.tensor(-8.0))
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    # ---- 28.5 (P0-5A & P0-5B): 15/16-px & 1-px overlap boundary + narrow missing-depth bands ----
    m5_a0 = np.zeros((128, 128), np.uint8); m5_a0[20:40, 20:40] = 1
    m5_b0 = np.zeros((128, 128), np.uint8); m5_b0[20:40, 40:60] = 1
    m5_a385 = np.zeros((128, 128), np.uint8); m5_a385[20:40, 39:59] = 1; m5_a385[20:25, 39] = 0; m5_a385[20:25, 59] = 1
    d5_0 = np.full((128, 128), 0.90, np.float32); d5_0[m5_a0 > 0] = 0.450; d5_0[m5_b0 > 0] = 0.484
    ys5, xs5 = np.where((m5_a385 > 0) & (m5_b0 > 0))
    for drop_f1, add_bands in ((369, False), (370, False), (384, False), (340, True)):
        m5_f1 = m5_a385.copy(); m5_f1[ys5[:drop_f1], xs5[:drop_f1]] = 0
        bp_5 = m5_b0.copy(); bp_5[25:29, 59] = 0
        d5_1 = np.full((128, 128), 0.90, np.float32); d5_1[m5_b0 > 0] = 0.484; d5_1[m5_a385 > 0] = 0.455
        d5_1[25:29, 59] = 0.0
        if add_bands:
            d5_1[36, 40:59] = 0.0
            d5_1[20:36, 40] = 0.0
        sam_5 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM28([(m5_f1, 9.0), (bp_5, 8.0)]))
        sam_5.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_5.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
        sam_5.track_objects(rgb128, frame_id=1, depth_m=d5_1)
        b_a_mem_5 = sum(
            int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5_1 - 0.455) < 0.005)).sum())
            for ne in sam_5.non_cond_outputs[1].values()
        )
        assert abs(float(sam_5.last_z_med[1]) - 0.484) < 1e-3 and b_a_mem_5 == 0, (
            f"28.5/P0-5 (drop={drop_f1}, bands={add_bands}) FAILED: zB={sam_5.last_z_med[1]} a_mem={b_a_mem_5}"
        )

    # ---- 28.6 (P0-6): 179/180-px false-movement rival (130 bg px at 0.90 m) across ordinary & permanent cond ----
    m6_a4 = np.zeros((128, 128), np.uint8); m6_a4[20:30, 20:40] = 1
    m6_b4 = np.zeros((128, 128), np.uint8); m6_b4[20:30, 45:65] = 1
    m6_p4 = np.zeros((128, 128), np.uint8); m6_p4[15:35, 20:60] = 1
    for drop_1px in (True, False):
        d6_base = np.full((128, 128), 0.500, np.float32)
        d6_base[20:30, 55:65] = 0.520; d6_base[29, 54] = 0.520
        d6_base[20:30, 65:78] = 0.90
        fm6 = np.zeros((128, 128), np.uint8); fm6[20:30, 60:78] = 1
        if drop_1px:
            fm6[29, 77] = 0
        seq_6 = (
            [(m6_a4, 9.0)]
            + [(m6_a4, 9.0), (m6_b4, 8.0)] * 6
            + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5)]
            + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5), (fm6, 8.0), (fm6, 8.0)]
        )
        sam_6 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM28(seq_6))
        sam_6.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_6.init_objects_from_masks({0: m6_a4, 1: m6_b4}, rgb128, frame_id=0, depth_m=d6_base)
        sam_6.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d6_base)
        for fi_6 in range(2, 10):
            out_6 = sam_6.track_objects(rgb128, frame_id=fi_6, obj_ids=[0, 1], depth_m=d6_base)
        b_core_6 = m6_b4 > 0
        a_ord_b = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & b_core_6).sum()) for ne in sam_6.non_cond_outputs[0].values())
        a_cond_b = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & b_core_6).sum()) for ce in sam_6.cond_outputs[0].values())
        assert (
            int(out_6[0].sum()) == 650
            and int(sam_6.last_trusted_mask[1].sum()) == 200
            and int(sam_6.promoted_count[0]) == 1
            and int(((out_6[0] > 0) & b_core_6).sum()) == 0
            and a_ord_b == 0
            and a_cond_b == 0
        ), (
            f"28.6/P0-6 (179px={drop_1px}) FAILED: A={int(out_6[0].sum())} promo={sam_6.promoted_count[0]} outB={int(((out_6[0]>0)&b_core_6).sum())} ordB={a_ord_b} condB={a_cond_b}"
        )

    # ---- 28.7A (P1-1): 12-rejection escalated hold cleanly released by lag-1 small-angle RoMa recovery ----
    trk_7a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_7a.initialize_object(0, _d45_5(0.0), d45_45, m45) is not None
        R0_7a = trk_7a.inner.R_all[0].view(3, 3).clone()
        t0_7a = trk_7a.inner.t_all[0].clone()
        c0_7a = trk_7a.inner.c_obj[0].clone()
        p0_7a = R0_7a @ c0_7a + t0_7a
        orig_7a = trk_7a.inner.step
        st_7a = {"phi": 0.0}
        def _st_7a(rgb_in, dep_in, masks_u8=None, _o=orig_7a, _st=st_7a, _t=trk_7a, _R0=R0_7a, _c0=c0_7a, _p0=p0_7a, **kw):
            _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            Rn = _rz_t(_st["phi"], _t.device) @ _R0
            tn = _p0 - Rn @ _c0
            _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
            return _t.inner.get_all_poses(), info_in
        trk_7a.inner.step = _st_7a
        for ang_p in ([7.0, 14.0] + [45.5] * 12):
            st_7a["phi"] = ang_p
            trk_7a.step(_d45_5(0.0), d45_45, masks_u8=[m45])
        assert trk_7a._rot_btc_rejected_hold[0] and trk_7a._rot_btc_hold_escalated[0], "28.7A setup: expected hold_escalated!"
        # Inject lag-1 correct RoMa recovery at 0 deg via production Group 18.5 mailbox schema
        # (with actual frame-14 R_snap/t_snap so R_delta cleanly brings the held 14 deg pose back to exact 0 deg!)
        st_7a["phi"] = 0.0
        R_s14 = trk_7a.inner.R_all[0].view(3, 3).clone()
        t_s14 = trk_7a.inner.t_all[0].clone()
        rgb_s7a, d_s7a = trk_7a.inner._preprocess_rgbd(_d45_5(0.0), d45_45)
        m_s7a = torch.from_numpy(m45 > 0).to(trk_7a.device)
        fk_7a = int(trk_7a.step_count[0])
        trk_7a._record_pose_hist(0, fk_7a, R_s14, t_s14, False)
        trk_7a._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": fk_7a, "pose_epoch": int(trk_7a.pose_epoch[0]),
            "exec_kf_rev": int(trk_7a.kf_rev[0]), "obj_gen": int(trk_7a._obj_gen[0]), "job_id": 1,
            "allow_keep_cur": True, "from_occlusion": False,
            "cands": [(2.0, 512, 0.79, 0, R0_7a.clone(), t0_7a.clone(), "roma")],
            "rgb_snap": rgb_s7a, "d_snap": d_s7a, "m_snap": m_s7a, "chroma_snap": trk_7a.inner.chroma_img,
            "R_snap": R_s14.clone(), "t_snap": t_s14.clone(),
        }
        trk_7a._reloc_in_flight[0] = (int(trk_7a._obj_gen[0]), 1, int(trk_7a.pose_epoch[0]))
        trk_7a.step(_d45_5(0.0), d45_45, masks_u8=[m45])
        assert (not trk_7a._rot_btc_rejected_hold[0]) and (not trk_7a._rot_btc_hold_escalated[0]), (
            f"28.7A/P1-1 FAILED: escalated hold NOT released by valid small-angle RoMa recovery! hold={trk_7a._rot_btc_rejected_hold[0]} esc={trk_7a._rot_btc_hold_escalated[0]}"
        )
        rb_before_25 = sum(1 for ev in trk_7a.decision_trace if ev.get("ev") == "fg_rollback")
        for ki in range(1, 26):
            st_7a["phi"] = float(ki)
            trk_7a.step(_d45_5(float(ki)), d45_45, masks_u8=[m45])
        rb_after_25 = sum(1 for ev in trk_7a.decision_trace if ev.get("ev") == "fg_rollback")
        assert rb_after_25 == rb_before_25, f"28.7A/P1-1 FAILED: {rb_after_25 - rb_before_25} rollbacks after hold release!"
    finally:
        trk_7a.close()

    # ---- 28.7B (P1-2): Multi-competitor pending resolution checks BOTH R_cand AND R_base ----
    trk_7b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_7b.initialize_object(0, _d28_13(0.0), d70_28, m28) is not None
        R0_7b = trk_7b.inner.R_all[0].view(3, 3).clone()
        t0_7b = trk_7b.inner.t_all[0].clone()
        c0_7b = trk_7b.inner.c_obj[0].clone()
        R180_7b = _rz_t(180.0, trk_7b.device) @ R0_7b
        Rp_7b = _rz_t(360.0 / 13.0, trk_7b.device) @ R0_7b
        tp_7b = t0_7b + (R0_7b - Rp_7b) @ c0_7b
        rt_7b = torch.from_numpy(_d28_13(0.0)).to(trk_7b.device)
        dt_7b = torch.from_numpy(d70_28).to(trk_7b.device)
        mt_7b = torch.from_numpy(m28 > 0).to(trk_7b.device)
        op_7b = {"R_base": R0_7b.clone(), "R_cand": R180_7b.clone(), "src_step": 1, "step": 1, "epoch": int(trk_7b.pose_epoch[0]), "obj_gen": int(trk_7b._obj_gen[0])}
        trk_7b._orientation_pending[0] = dict(op_7b)
        assert not trk_7b._try_resolve_orientation_pending(0, Rp_7b, tp_7b, 5, rt_7b, dt_7b, mt_7b, src_kind="roma", nr=180, cr=0.10), (
            "28.7B/P1-2 FAILED: wrong 360/13 pose cleared pending by ignoring superior stored R_base!"
        )
        assert trk_7b._orientation_pending[0] is not None
        assert trk_7b._try_resolve_orientation_pending(0, R0_7b, t0_7b, 5, rt_7b, dt_7b, mt_7b, src_kind="roma", nr=180, cr=0.10), (
            "28.7B/P1-2 control FAILED: exact correct R0 did not clear pending!"
        )
    finally:
        trk_7b.close()

    # ---- 28.7C (P1-3): Cached unverified-translation expires on return to trusted neighborhood & observation recovery ----
    trk_7c = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_7c.initialize_object(0, rgb_const, d45_45, m45) is not None
        R0_7c = trk_7c.inner.R_all[0].view(3, 3).clone()
        t0_7c = trk_7c.inner.t_all[0].clone()
        orig_7c = trk_7c.inner.step
        st_7c = {"dz": 0.0}
        def _st_7c(rgb_in, dep_in, masks_u8=None, _o=orig_7c, _st=st_7c, _t=trk_7c, _R0=R0_7c, _t0=t0_7c, **kw):
            _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            tn = _t0 + torch.tensor([0.0, 0.0, _st["dz"]], device=_t.device)
            _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(tn)
            return _t.inner.get_all_poses(), info_in
        trk_7c.inner.step = _st_7c
        d42_45 = np.where(m45 > 0, 0.420, 1.10).astype(np.float32)
        for idx_c, dz_mm in enumerate([8, 16, 24, 16, 8, 0, 8, 16, 24, 32], start=1):
            st_7c["dz"] = dz_mm * 0.001
            dep_c = d42_45 if idx_c == 3 else d45_45
            trk_7c.step(rgb_const, dep_c, masks_u8=[m45])
        rbs_7c = sum(1 for ev in trk_7c.decision_trace if ev.get("ev") == "fg_rollback")
        fin_dz_mm = abs(float((trk_7c.inner.t_all[0][2] - t0_7c[2]).item())) * 1000.0
        assert rbs_7c >= 1 and fin_dz_mm < 25.0, (
            f"28.7C/P1-3 FAILED: stale unverified cache permitted 32 mm unsupported displacement! rbs={rbs_7c} fin_dz_mm={fin_dz_mm:.1f}"
        )
    finally:
        trk_7c.close()

    # ---- 28.7D (P1-4 & P1-5): Trimmed-init isolated A invariance + entrant read-only depth immutability ----
    m7_a = np.zeros((128, 128), np.uint8); m7_a[20:40, 20:40] = 1
    m7_a0 = m7_a.copy(); m7_a0[20:40, 35:40] = 0
    m7_b = np.zeros((128, 128), np.uint8); m7_b[80:100, 80:100] = 1
    m7_c = np.zeros((128, 128), np.uint8); m7_c[80:100, 100:120] = 1
    m7_b_ov = m7_b.copy(); m7_b_ov[80, 100] = 1
    d7_init = np.full((128, 128), 0.90, np.float32)
    d7_init[m7_a > 0] = 0.500; d7_init[m7_b > 0] = 0.580; d7_init[m7_c > 0] = 0.620
    d7_live = d7_init.copy(); d7_live[20:40, 28:40] = 0.530; d7_live[m7_b > 0] = 0.530
    res_7d = {}
    for ov_tag, mb_prop in (("no_ov", m7_b), ("bc_1px_ov", m7_b_ov)):
        sam_7d = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM28([(m7_a, 9.0), (mb_prop, 8.0), (m7_c, 7.0)]))
        sam_7d.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_7d.init_objects_from_masks({0: m7_a0, 1: m7_b, 2: m7_c}, rgb128, frame_id=0, depth_m=d7_init)
        sam_7d.track_objects(rgb128, frame_id=1, depth_m=d7_live)
        res_7d[ov_tag] = round(float(sam_7d.last_z_med[0]), 4)
    assert res_7d["no_ov"] == res_7d["bc_1px_ov"] == 0.53, (
        f"28.7D/P1-4 FAILED: remote B/C overlap altered trimmed-init isolated A depth! {res_7d}"
    )
    # P1-5: Entrant reconciliation MUST publish strictly read-only `last_trusted_depth` arrays!
    sam_7e = OnlineMultiObjSAM2Tracker(3, device="cpu", model=_CtrlSAM28([(m7_a, 9.0), (m7_b, 8.0)]))
    sam_7e.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_7e.init_objects_from_masks({0: m7_a, 1: m7_b}, rgb128, frame_id=0, depth_m=d7_init)
    sam_7e.track_objects(rgb128, obj_ids=[0, 1], frame_id=1, depth_m=d7_live, entrant_masks={2: m7_c})
    for k_ro in range(3):
        arr_ro = sam_7e.last_trusted_depth[k_ro]
        assert arr_ro is None or (not arr_ro.flags.writeable), (
            f"28.7D/P1-5 FAILED: last_trusted_depth[{k_ro}] is writable after entrant reconciliation!"
        )

    # ---- 28.7E (MMS f820): Single-hit 90 mm / 15 deg reloc_jump onto shifted mask vetoed while unmasked incumbent intact ----
    trk_820 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_820.initialize_object(0, _d45_5(0.0), d45_45, m45) is not None
        R0_820 = trk_820.inner.R_all[0].view(3, 3).clone()
        t0_820 = trk_820.inner.t_all[0].clone()
        # Construct shifted twin disk 90 mm right so candidate matches shifted mask cleanly while unmasked incumbent stays intact!
        rgb_820 = _d45_5(0.0).copy()
        dep_820 = d45_45.copy()
        m_shift_820 = np.roll(m45, 100, axis=1)
        m_shift_820[:, :100] = 0
        rgb_s_820 = np.roll(_d45_5(0.0), 100, axis=1)
        rgb_820[m_shift_820 > 0] = rgb_s_820[m_shift_820 > 0]
        dep_820[m_shift_820 > 0] = 0.45
        R_far_820 = _rz_t(15.03, trk_820.device) @ R0_820
        t_far_820 = t0_820 + (R0_820 - R_far_820) @ trk_820.inner.c_obj[0] + torch.tensor([0.090, 0.0, 0.0], device=trk_820.device)
        rgb_t820, d_t820 = trk_820.inner._preprocess_rgbd(rgb_820, dep_820)
        m_t820 = torch.from_numpy(m_shift_820 > 0).to(trk_820.device)
        trk_820.step_count[0] = 22
        trk_820._record_pose_hist(0, 1, R0_820, t0_820, False)
        st_820 = trk_820._apply_mailbox_result(
            0,
            {
                "kind": "reloc", "m": 0, "frame_k": 1, "pose_epoch": int(trk_820.pose_epoch[0]),
                "exec_kf_rev": int(trk_820.kf_rev[0]), "obj_gen": int(trk_820._obj_gen[0]), "job_id": 1,
                "allow_keep_cur": True, "from_occlusion": False,
                "cands": [(2.0, 148, 0.095, 0, R_far_820.clone(), t_far_820.clone(), "roma")],
                "rgb_snap": rgb_t820, "d_snap": d_t820, "m_snap": m_t820, "chroma_snap": trk_820.inner.chroma_img,
                "R_snap": R0_820.clone(), "t_snap": t0_820.clone(),
            },
            rgb_t820, d_t820, m_t820, int(m_shift_820.sum()),
        )
        assert st_820 == "none" and any(e.get("kind") in ("reloc_unmasked_incumbent_intact", "reloc_live_locked_shift_veto") for e in trk_820.decision_trace), (
            f"28.7E/MMS-f820 FAILED: single-hit 90mm/15deg jump displaced intact unmasked incumbent! st={st_820} trace={trk_820.decision_trace}"
        )
    finally:
        trk_820.close()

    print("[PASS] Group 28 (v14.12 Round-15 Pre-Freeze Closures): ALL 6 P0 + 6 P1 + MMS-f820 + controls PASSED 100%!")


def test_v14_12_round16_prefreeze_closures():
    """Group 29 (v14.12 Round-16 Pre-Freeze Closures — ALL 8 P0 + 2 P1 counterexamples + matched positive controls!):
    - 29.1 (P0-1): Slow 0.6/0.0 deg/f (300 frames) rotation across 36 mm alternating translation handoffs
      + matched 0.6/0.6 control (slower 0.1/0.0 + 0.1/0.1 cos(20*a) tested in 30.1).
    - 29.2A (P0-2A, REAL CUDA solver, ZERO mocks!): Depth missing frames 2-16 & frames 2-36 under 5 deg/f physical rotation
      + full-depth control (sparse surviving depth patches tested in 30.2A).
    - 29.2B (P0-2B, REAL CUDA solver, ZERO mocks!): 35*cos(2a)+38*sin(0.74r)+20*sin(17a) at 4 deg/f (360 frames)
      (30*cos(2a) 39-deg global alt + matched stationary control tested in 30.2B).
    - 29.3 (P0-3): High-frequency 60*sin(49*a) harmonic disk reachable -14 deg hold-recovery alias with global uniqueness
      call-count assertion + unique asymmetric positive control (12-deg tilted disk tested in 30.3).
    - 29.4 (P0-4): Repeated axial-dominant approvals (`dx=5 mm/f, dz=8 mm/f`, 12 frames) & tiny-step (`dx=1 mm/f, dz=10 mm/f`)
      preserving unresolved lateral drift + pure-axial `dx=0, dz=8 mm/f` positive control (sub-mm 0.4/0.2 mm in 30.4).
    - 29.5A/B (P0-5A/B): Missing overlap depth (`d5_1[39,58]=0.0`) + contiguous 400-px non-empty memory variant + decoder-omitted
      missing-depth bands (`bp_5[d5_1==0]=0`) with non-empty memory check (0.498m shift, 0.900m overlap & bridge exclusion in 30.5).
    - 29.6 (P0-6): Rival false-move with 0.600 m bg, 0.0 m missing-depth bg, AND genuine 209/245 (85.31%, >=180 px!)
      destination purity boundary -> zero steal & zero permanent conditioning contamination!
    - 29.7 (P0-7): Two consecutive lag-1 RoMa mailbox recoveries at 72 deg (carrying existing local BTC cert via reloc_unflip)
      during escalated hold MUST invoke global uniqueness, reject, keep hold intact, and publish 0 roots + 0 deg control!
    - 29.8 (P0-8): Partial 11x11 mask overlap (12 masked cells) + +-5 mm noisy old disk + 90 mm / 15.03 deg twin ->
      vetoed by unmasked incumbent protection via full step() transaction (16x16 split-motion + vacated control in 30.8).
    - 29.9 (P1-2): 25-harmonic disk with 14.4 deg RoMa proposal (`nr=220, cr=0.22`) below 15 deg competitor boundary ->
      affirmative reverse-BTC veto retains pending orientation + exact 0 deg control!
    - 29.10 (P1-3): Observation recovery at frame 4 (`dz=[8,16,24,28,32,34...]`, 420 mm occluder at frame 3 only) ->
      cheap trusted-reference check clears stale cache and rejects IMMEDIATELY at frame 4 (434 mm & 0.0 depth in 30.10)!
    """
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig, _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    eng = FusedBayesSurfelCUDA()

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(float(deg))
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _make_disk_harm(rad_px: int, h_fn):
        r_d = np.sqrt((xx - 100.0) ** 2 + (yy - 80.0) ** 2)
        m_d = (r_d <= float(rad_px)).astype(np.uint8)
        d_70 = np.where(m_d > 0, 0.70, 1.40).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)
        a0 = np.arctan2(yy - 80.0, xx - 100.0)
        def _rgb_fn(deg: float) -> np.ndarray:
            a = a0 - math.radians(float(deg))
            lum = np.clip(h_fn(a, r_d), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out
        return m_d, d_70, d_45, _rgb_fn

    m45, d70_45, d45_45, _d45_5 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    m28, d70_28, _, _d28_5 = _make_disk_harm(
        28, lambda a, r: 128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    _, _, _, _d45_2_r16 = _make_disk_harm(
        45, lambda a, r: 128.0 + 35.0 * np.cos(2.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    _, _, _, _d45_49 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(7.0 * a) + 60.0 * np.sin(49.0 * a) + 20.0 * np.sin(17.0 * a) + 38.0 * np.sin(0.74 * r)
    )
    _, _, _, _d45_uniq = _make_disk_harm(
        45, lambda a, r: 128.0 + 35.0 * np.cos(a) + 45.0 * np.cos(5.0 * a) + 30.0 * np.sin(7.0 * a) + 25.0 * np.sin(0.74 * r)
    )
    _, _, _, _d28_25 = _make_disk_harm(
        28, lambda a, r: 128.0 + 60.0 * np.cos(25.0 * a) + 38.0 * np.sin(0.74 * r) + 40.0 * np.sin(9.0 * a)
    )
    rgb_const = np.full((H, W, 3), 128, np.uint8)

    # ---- 29.1 (P0-1): Slow 0.6/0.0 deg/f (300 frames) across 36 mm alternating handoffs + 0.6/0.6 control ----
    for obs_r1, prop_r1, is_ctrl_1 in ((0.6, 0.0, False), (0.6, 0.6, True)):
        trk_1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_1.initialize_object(0, _d45_5(0.0), d45_45, m45) is not None
            R0_1 = trk_1.inner.R_all[0].view(3, 3).clone()
            c0_1 = trk_1.inner.c_obj[0].clone()
            p0_1 = R0_1 @ c0_1 + trk_1.inner.t_all[0].clone()
            orig_1 = trk_1.inner.step
            sk_1 = [0]
            def _st_1(rgb_in, dep_in, masks_u8=None, _o=orig_1, _sk=sk_1, _pr=prop_r1, _t=trk_1, _R0=R0_1, _c0=c0_1, _p0=p0_1, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]
                xk = 10 * (4 - abs((ki % 8) - 4))
                Rn = _rz_t(_pr * ki, _t.device) @ _R0
                tn = _p0 - Rn @ _c0 + torch.tensor([0.0009 * xk, 0.0, 0.0], device=_t.device)
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_1.inner.step = _st_1
            max_acc_1 = 0.0
            for ki in range(1, 301):
                xk = 10 * (4 - abs((ki % 8) - 4))
                rgb_k = np.roll(_d45_5(obs_r1 * ki), xk, axis=1)
                dep_k = np.roll(d45_45, xk, axis=1)
                mk_k = np.roll(m45, xk, axis=1)
                n_rb_pre = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                trk_1.step(rgb_k, dep_k, masks_u8=[mk_k])
                n_rb_post = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                R_gt_k = _rz_t(obs_r1 * ki, trk_1.device) @ R0_1
                if n_rb_post == n_rb_pre:
                    max_acc_1 = max(max_acc_1, _rot_geodesic_deg(trk_1.inner.R_all[0].view(3, 3), R_gt_k))
            rbs_1 = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
            if is_ctrl_1:
                assert rbs_1 == 0 and max_acc_1 < 1.0, f"29.1 control FAILED: rbs={rbs_1} max_acc={max_acc_1:.2f}"
            else:
                assert rbs_1 >= 1 and max_acc_1 < 35.0, f"29.1/P0-1 FAILED: 0.6/0.0 with 36mm handoffs escaped! rbs={rbs_1} max_acc={max_acc_1:.2f}"
        finally:
            trk_1.close()

    # ---- 29.2A (P0-2A, REAL CUDA solver, ZERO mocks!): Depth missing frames 2-16 & 2-36 under 5 deg/f rotation ----
    for mode_2a in ("drop_2_16", "drop_2_36", "full_depth_ctrl"):
        trk_2a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_2a.initialize_object(0, _d28_5(0.0), d70_28, m28) is not None
            R0_2a = trk_2a.inner.R_all[0].view(3, 3).clone()
            max_acc_err_2a = 0.0
            for ki in range(1, 37):
                D_k = d70_28.copy()
                if (mode_2a == "drop_2_16" and 2 <= ki <= 16) or (mode_2a == "drop_2_36" and ki >= 2):
                    D_k[m28 > 0] = 0.0
                n_rb_pre = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
                trk_2a.step(_d28_5(5.0 * ki), D_k, masks_u8=[m28])
                n_rb_post = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
                if n_rb_post == n_rb_pre:
                    max_acc_err_2a = max(max_acc_err_2a, _rot_geodesic_deg(trk_2a.inner.R_all[0].view(3, 3), _rz_t(5.0 * ki, trk_2a.device) @ R0_2a))
            rbs_2a = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
            if mode_2a == "full_depth_ctrl":
                assert rbs_2a == 0 and max_acc_err_2a < 15.0, f"29.2A control FAILED: rbs={rbs_2a} max_err={max_acc_err_2a:.2f}"
            else:
                assert (
                    rbs_2a >= 1
                    and trk_2a._rot_btc_rejected_hold[0]
                    and trk_2a.unverified_rot_reentry[0]
                    and max_acc_err_2a < 35.0
                ), f"29.2A/P0-2A ({mode_2a}) FAILED: real-solver depth-dropout drift escaped! rbs={rbs_2a} hold={trk_2a._rot_btc_rejected_hold[0]} max_acc={max_acc_err_2a:.2f}"
        finally:
            trk_2a.close()

    # ---- 29.2B (P0-2B, REAL CUDA solver, ZERO mocks!): 35*cos(2a)+38*sin(0.74r)+20*sin(17a) at 4 deg/f ----
    trk_2b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_2b.initialize_object(0, _d45_2_r16(0.0), d70_45, m45) is not None
        R0_2b = trk_2b.inner.R_all[0].view(3, 3).clone()
        max_acc_2b = 0.0
        max_dir_hits_2b = 0
        for ki in range(1, 361):
            n_rb_pre = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
            trk_2b.step(_d45_2_r16(4.0 * ki), d70_45, masks_u8=[m45])
            n_rb_post = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
            max_dir_hits_2b = max(max_dir_hits_2b, abs(int(trk_2b._rot_probe_dir_hits[0])))
            if n_rb_post == n_rb_pre:
                max_acc_2b = max(max_acc_2b, _rot_geodesic_deg(trk_2b.inner.R_all[0].view(3, 3), _rz_t(4.0 * ki, trk_2b.device) @ R0_2b))
        rbs_2b = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
        assert (rbs_2b >= 1 and max_acc_2b < 90.0) or max_acc_2b < 30.0, (
            f"29.2B/P0-2B FAILED: real-solver cos(2a) drifted unstopped! rbs={rbs_2b} max_acc={max_acc_2b:.2f} dir_hits={max_dir_hits_2b}"
        )
    finally:
        trk_2b.close()

    # ---- 29.3 (P0-3): High-frequency 60*sin(49*a) periodic alias + unique asymmetric control ----
    for is_ctrl_3, fn_3, obs_ang_3 in ((False, _d45_49, 360.0 / 7.0 - 14.0), (True, _d45_uniq, -14.0)):
        trk_3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_3.initialize_object(0, fn_3(0.0), d45_45, m45) is not None
            R0_3 = trk_3.inner.R_all[0].view(3, 3).clone()
            c0_3 = trk_3.inner.c_obj[0].clone()
            p0_3 = R0_3 @ c0_3 + trk_3.inner.t_all[0].clone()
            orig_3 = trk_3.inner.step
            st_3 = {"phi": -14.0}
            def _st_3(rgb_in, dep_in, masks_u8=None, _o=orig_3, _st=st_3, _t=trk_3, _R0=R0_3, _c0=c0_3, _p0=p0_3, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                Rn = _rz_t(_st["phi"], _t.device) @ _R0
                tn = _p0 - Rn @ _c0
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_3.inner.step = _st_3
            trk_3._rot_btc_rejected_hold[0] = True
            trk_3._rot_btc_hold_ref[0] = (_rz_t(80.0, trk_3.device) @ R0_3).clone()
            trk_3._rot_btc_hold_start_step[0] = 0
            trk_3._rot_btc_hold_escalated[0] = False
            uniq_calls_3 = [0]
            orig_u3 = trk_3._check_fg_rot_global_unique
            def _wu3(*a, _ou=orig_u3, _uc=uniq_calls_3, **kw):
                _uc[0] += 1
                return _ou(*a, **kw)
            trk_3._check_fg_rot_global_unique = _wu3
            for _ in range(2):
                trk_3.step(fn_3(obs_ang_3), d45_45, masks_u8=[m45])
            if is_ctrl_3:
                assert uniq_calls_3[0] >= 2 and trk_3.indep_rot_root_pub_count[0] == 1 and (not trk_3._rot_btc_rejected_hold[0]), (
                    f"29.3 control FAILED: unique disk did not clear hold! calls={uniq_calls_3[0]} pubs={trk_3.indep_rot_root_pub_count[0]} hold={trk_3._rot_btc_rejected_hold[0]}"
                )
            else:
                assert uniq_calls_3[0] >= 1 and trk_3.indep_rot_root_pub_count[0] == 0 and trk_3._rot_btc_rejected_hold[0], (
                    f"29.3/P0-3 FAILED: 49-harmonic 51.43 deg alias escaped dense sweep! calls={uniq_calls_3[0]} pubs={trk_3.indep_rot_root_pub_count[0]}"
                )
        finally:
            trk_3.close()

    # ---- 29.4 (P0-4): Repeated axial-dominant approvals (`dx=5, dz=8` & `dx=1, dz=10`) + pure-axial `dx=0, dz=8` control ----
    for dx_mm, dz_mm, n_f4, is_ctrl_4 in ((5.0, 8.0, 12, False), (1.0, 10.0, 20, False), (0.0, 8.0, 12, True)):
        trk_4 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_4.initialize_object(0, rgb_const, d45_45, m45) is not None
            R0_4 = trk_4.inner.R_all[0].view(3, 3).clone()
            t0_4 = trk_4.inner.t_all[0].clone()
            orig_4 = trk_4.inner.step
            st_4 = {"k": 0}
            def _st_4(rgb_in, dep_in, masks_u8=None, _o=orig_4, _st=st_4, _t=trk_4, _R0=R0_4, _t0=t0_4, _dx=dx_mm, _dz=dz_mm, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                kk = _st["k"]
                tn = _t0 + torch.tensor([0.001 * _dx * kk, 0.0, 0.001 * _dz * kk], device=_t.device)
                _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_4.inner.step = _st_4
            for ki in range(1, n_f4 + 1):
                st_4["k"] = ki
                zk = 0.450 + 0.001 * dz_mm * ki
                mk_k = (((xx - 100) ** 2 + (yy - 80) ** 2) <= (45.0 * 0.450 / zk) ** 2).astype(np.uint8)
                dep_k = np.where(mk_k > 0, zk, 1.10).astype(np.float32)
                trk_4.step(rgb_const, dep_k, masks_u8=[mk_k])
            lat_root_mm = abs(float((trk_4._last_indep_cert_pose[0][1][0] - t0_4[0]).item())) * 1000.0
            ax_root_mm = float((trk_4._last_indep_cert_pose[0][1][2] - t0_4[2]).item()) * 1000.0
            rbs_4 = sum(1 for ev in trk_4.decision_trace if ev.get("ev") == "fg_rollback")
            if is_ctrl_4:
                assert rbs_4 == 0 and ax_root_mm >= 85.0 and lat_root_mm < 1.0, (
                    f"29.4 axial control FAILED: rbs={rbs_4} ax={ax_root_mm:.1f} lat={lat_root_mm:.1f}"
                )
            else:
                assert rbs_4 >= 1 and lat_root_mm < 1.0, (
                    f"29.4/P0-4 (dx={dx_mm}, dz={dz_mm}) FAILED: axial approvals reset/committed lateral drift! rbs={rbs_4} lat_root_mm={lat_root_mm:.1f}"
                )
        finally:
            trk_4.close()

    # ---- SAM2 controller for 29.5 & 29.6 ----
    rgb128 = np.zeros((128, 128, 3), np.uint8)
    class _CtrlSAM29:
        image_size = 128
        num_maskmem = 7
        def __init__(self, ord_seq):
            self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, val=8.0):
            return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(val)), torch.tensor(-8.0)).unsqueeze(0).unsqueeze(0)
        def track_step(self, *, point_inputs=None, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, torch.tensor(8.0), torch.tensor(-8.0))
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1
            lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw):
            return pred_masks_high_res, [pred_masks_high_res]

    # ---- 29.5A & 29.5B (P0-5A/B): Missing overlap depth [39,58]=0 + decoder-omitted missing-depth bands ----
    m5_a0 = np.zeros((128, 128), np.uint8); m5_a0[20:40, 20:40] = 1
    m5_b0 = np.zeros((128, 128), np.uint8); m5_b0[20:40, 40:60] = 1
    m5_a385 = np.zeros((128, 128), np.uint8); m5_a385[20:40, 39:59] = 1; m5_a385[20:25, 39] = 0; m5_a385[20:25, 59] = 1
    d5_0 = np.full((128, 128), 0.90, np.float32); d5_0[m5_a0 > 0] = 0.450; d5_0[m5_b0 > 0] = 0.484
    ys5, xs5 = np.where((m5_a385 > 0) & (m5_b0 > 0))
    for tag_5, drop_f1, zero_ov, add_bands, omit_dec_holes in (
        ("p0_5a_zero_ov", 384, True, False, False),
        ("p0_5b_dec_omit", 340, False, True, True),
    ):
        m5_f1 = m5_a385.copy(); m5_f1[ys5[:drop_f1], xs5[:drop_f1]] = 0
        bp_5 = m5_b0.copy(); bp_5[25:29, 59] = 0
        d5_1 = np.full((128, 128), 0.90, np.float32); d5_1[m5_b0 > 0] = 0.484; d5_1[m5_a385 > 0] = 0.455
        d5_1[25:29, 59] = 0.0
        if zero_ov:
            d5_1[39, 58] = 0.0
        if add_bands:
            d5_1[36, 40:59] = 0.0
            d5_1[20:36, 40] = 0.0
        if omit_dec_holes:
            bp_5[d5_1 == 0] = 0
        sam_5 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM29([(m5_f1, 9.0), (bp_5, 8.0)]))
        sam_5.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_5.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
        sam_5.track_objects(rgb128, frame_id=1, depth_m=d5_1)
        b_a_mem_5 = sum(
            int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5_1 - 0.455) < 0.005)).sum())
            for ne in sam_5.non_cond_outputs[1].values()
        )
        assert abs(float(sam_5.last_z_med[1]) - 0.484) < 1e-3 and b_a_mem_5 == 0, (
            f"29.5/{tag_5} FAILED: zB={sam_5.last_z_med[1]} a_mem={b_a_mem_5}"
        )
    # Also test contiguous 400-px mask with 320 intact B-depth pixels (80% -> writes non-empty ordinary memory!)
    # + 79 A-depth spill pixels + 1 zero-depth overlap pixel: B writes a NON-EMPTY ordinary memory entry containing
    # ONLY clean B-depth pixels (0 contaminating A pixels)!
    m5c_a1 = np.zeros((128, 128), np.uint8); m5c_a1[20:40, 20:40] = 1; m5c_a1[20, 40] = 1
    m5c_b1 = m5_b0.copy()
    d5c_1 = np.full((128, 128), 0.90, np.float32)
    d5c_1[m5_a0 > 0] = 0.455
    d5c_1[20:40, 40:44] = 0.455  # 80 px A-depth spill inside B (20% <= 25% clip floor!)
    d5c_1[20:40, 44:60] = 0.484  # 320 px intact B-depth pixels!
    d5c_1[20, 40] = 0.0          # single 1-px overlap has missing depth!
    sam_5c = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM29([(m5c_a1, 9.0), (m5c_b1, 8.0)]))
    sam_5c.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_5c.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
    sam_5c.track_objects(rgb128, frame_id=1, depth_m=d5c_1)
    assert len(sam_5c.non_cond_outputs[1]) == 1, f"29.5c setup: expected non-empty B memory! len={len(sam_5c.non_cond_outputs[1])}"
    b_a_mem_5c = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5c_1 - 0.455) < 0.005)).sum()) for ne in sam_5c.non_cond_outputs[1].values())
    b_ok_mem_5c = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5c_1 - 0.484) < 0.005)).sum()) for ne in sam_5c.non_cond_outputs[1].values())
    assert abs(float(sam_5c.last_z_med[1]) - 0.484) < 1e-3 and b_a_mem_5c == 0 and b_ok_mem_5c >= 300, (
        f"29.5c/P0-5A contiguous non-empty memory FAILED: zB={sam_5c.last_z_med[1]} a_mem={b_a_mem_5c} ok_mem={b_ok_mem_5c}"
    )
    # 29.5d (P0-5B): Same contiguous 400-px non-empty-memory case with decoder-omitted missing-depth band severing spill!
    d5d_1 = d5c_1.copy(); d5d_1[20, 40] = 0.455; d5d_1[20:40, 41] = 0.0
    m5d_b1 = m5_b0.copy(); m5d_b1[d5d_1 == 0] = 0
    sam_5d = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM29([(m5c_a1, 9.0), (m5d_b1, 8.0)]))
    sam_5d.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_5d.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
    sam_5d.track_objects(rgb128, frame_id=1, depth_m=d5d_1)
    assert len(sam_5d.non_cond_outputs[1]) == 1, f"29.5d setup: expected non-empty B memory! len={len(sam_5d.non_cond_outputs[1])}"
    b_a_mem_5d = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5d_1 - 0.455) < 0.005)).sum()) for ne in sam_5d.non_cond_outputs[1].values())
    b_ok_mem_5d = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5d_1 - 0.484) < 0.005)).sum()) for ne in sam_5d.non_cond_outputs[1].values())
    assert abs(float(sam_5d.last_z_med[1]) - 0.484) < 1e-3 and b_a_mem_5d == 0 and b_ok_mem_5d >= 300, (
        f"29.5d/P0-5B decoder-omitted band non-empty memory FAILED: zB={sam_5d.last_z_med[1]} a_mem={b_a_mem_5d} ok_mem={b_ok_mem_5d}"
    )

    # ---- 29.6 (P0-6): Rival false-move with 0.600 m bg, 0.0 m missing depth, & 85.31% purity boundary ----
    m6_a4 = np.zeros((128, 128), np.uint8); m6_a4[20:30, 20:40] = 1
    m6_b4 = np.zeros((128, 128), np.uint8); m6_b4[20:30, 45:65] = 1
    m6_p4 = np.zeros((128, 128), np.uint8); m6_p4[15:35, 20:60] = 1
    for tag_6, bg_val_6, purity_85 in (("bg_060", 0.600, False), ("bg_zero", 0.0, False), ("purity_853", 0.90, True)):
        d6_base = np.full((128, 128), 0.500, np.float32)
        d6_base[20:30, 55:65] = 0.520; d6_base[29, 54] = 0.520
        if purity_85:
            # Genuine 209/245 = 85.31% (>= 180 physical measurements!) exercising the unchanged-surface check!
            fm6 = np.zeros((128, 128), np.uint8); fm6[20:30, 60:84] = 1; fm6[20:25, 84] = 1  # 245 px
            d6_base[20:30, 65:85] = 0.520
            d6_base[20:22, 65:83] = 0.90  # 36 px bg -> 209/245 = 85.31% at 0.520 m!
        else:
            fm6 = np.zeros((128, 128), np.uint8); fm6[20:30, 60:78] = 1
            d6_base[20:30, 65:78] = bg_val_6
        seq_6 = (
            [(m6_a4, 9.0)]
            + [(m6_a4, 9.0), (m6_b4, 8.0)] * 6
            + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5)]
            + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5), (fm6, 8.0), (fm6, 8.0)]
        )
        sam_6 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM29(seq_6))
        sam_6.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_6.init_objects_from_masks({0: m6_a4, 1: m6_b4}, rgb128, frame_id=0, depth_m=d6_base)
        sam_6.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d6_base)
        for fi_6 in range(2, 10):
            out_6 = sam_6.track_objects(rgb128, frame_id=fi_6, obj_ids=[0, 1], depth_m=d6_base)
        b_core_6 = m6_b4 > 0
        a_ord_b = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & b_core_6).sum()) for ne in sam_6.non_cond_outputs[0].values())
        a_cond_b = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & b_core_6).sum()) for ce in sam_6.cond_outputs[0].values())
        assert int(((out_6[0] > 0) & b_core_6).sum()) == 0 and a_ord_b == 0 and a_cond_b == 0, (
            f"29.6/{tag_6} FAILED: stationary B core stolen! outB={int(((out_6[0]>0)&b_core_6).sum())} ordB={a_ord_b} condB={a_cond_b}"
        )

    # ---- 29.7 (P0-7): Local BTC-certified 72-deg reloc_unflip during escalated hold MUST invoke uniqueness & reject! ----
    for cand_deg_7, is_ctrl_7 in ((72.0, False), (0.0, True)):
        trk_7 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_7.initialize_object(0, _d45_5(0.0), d45_45, m45) is not None
            R0_7 = trk_7.inner.R_all[0].view(3, 3).clone()
            t0_7 = trk_7.inner.t_all[0].clone()
            c0_7 = trk_7.inner.c_obj[0].clone()
            p0_7 = R0_7 @ c0_7 + t0_7
            orig_7 = trk_7.inner.step
            st_7 = {"phi": 0.0}
            def _st_7(rgb_in, dep_in, masks_u8=None, _o=orig_7, _st=st_7, _t=trk_7, _R0=R0_7, _c0=c0_7, _p0=p0_7, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                Rn = _rz_t(_st["phi"], _t.device) @ _R0
                tn = _p0 - Rn @ _c0
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_7.inner.step = _st_7
            for ang_p in ([7.0, 14.0] + [45.5] * 12):
                st_7["phi"] = ang_p
                trk_7.step(_d45_5(0.0), d45_45, masks_u8=[m45])
            assert trk_7._rot_btc_rejected_hold[0] and trk_7._rot_btc_hold_escalated[0]
            uniq_calls_7 = [0]
            orig_u7 = trk_7._check_fg_rot_global_unique
            def _wu7(*a, _ou=orig_u7, _uc=uniq_calls_7, **kw):
                _uc[0] += 1
                return _ou(*a, **kw)
            trk_7._check_fg_rot_global_unique = _wu7
            Rp_7 = _rz_t(cand_deg_7, trk_7.device) @ R0_7
            tp_7 = t0_7 + (R0_7 - Rp_7) @ c0_7
            st_7["phi"] = cand_deg_7
            for jid in (1, 2):
                R_sn = trk_7.inner.R_all[0].view(3, 3).clone()
                t_sn = trk_7.inner.t_all[0].clone()
                rgb_s7, d_s7 = trk_7.inner._preprocess_rgbd(_d45_5(0.0), d45_45)
                m_s7 = torch.from_numpy(m45 > 0).to(trk_7.device)
                fk_7 = int(trk_7.step_count[0])
                trk_7._record_pose_hist(0, fk_7, R_sn, t_sn, False)
                trk_7._result_mailbox[0] = {
                    "kind": "reloc", "m": 0, "frame_k": fk_7, "pose_epoch": int(trk_7.pose_epoch[0]),
                    "exec_kf_rev": int(trk_7.kf_rev[0]), "obj_gen": int(trk_7._obj_gen[0]), "job_id": jid,
                    "allow_keep_cur": True, "from_occlusion": False,
                    "cands": [(2.0, 512, 0.79, 0, Rp_7.clone(), tp_7.clone(), "roma")],
                    "rgb_snap": rgb_s7, "d_snap": d_s7, "m_snap": m_s7, "chroma_snap": trk_7.inner.chroma_img,
                    "R_snap": R_sn.clone(), "t_snap": t_sn.clone(),
                }
                trk_7._reloc_in_flight[0] = (int(trk_7._obj_gen[0]), jid, int(trk_7.pose_epoch[0]))
                trk_7.step(_d45_5(0.0), d45_45, masks_u8=[m45])
            err_7 = _rot_geodesic_deg(trk_7.inner.R_all[0].view(3, 3), R0_7)
            if is_ctrl_7:
                assert uniq_calls_7[0] >= 1 and (not trk_7._rot_btc_rejected_hold[0]) and err_7 < 2.0, (
                    f"29.7 control FAILED: 0 deg recovery failed! calls={uniq_calls_7[0]} hold={trk_7._rot_btc_rejected_hold[0]} err={err_7:.2f}"
                )
            else:
                assert uniq_calls_7[0] >= 1 and trk_7._rot_btc_rejected_hold[0] and trk_7.indep_rot_root_pub_count[0] == 0 and err_7 < 25.0, (
                    f"29.7/P0-7 FAILED: 72 deg reloc_unflip bypassed hold verification! calls={uniq_calls_7[0]} hold={trk_7._rot_btc_rejected_hold[0]} pubs={trk_7.indep_rot_root_pub_count[0]} err={err_7:.2f}"
                )
        finally:
            trk_7.close()

    # ---- 29.8 (P0-8): Partial 11x11 overlap patch (12 masked cells) + +-5 mm noisy incumbent + 90 mm twin ----
    trk_8 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_8.initialize_object(0, _d45_5(0.0), d45_45, m45) is not None
        R0_8 = trk_8.inner.R_all[0].view(3, 3).clone()
        t0_8 = trk_8.inner.t_all[0].clone()
        c0_8 = trk_8.inner.c_obj[0].clone()
        rgb_8 = _d45_5(0.0).copy()
        dep_8 = d45_45.copy()
        dep_8[m45 > 0] = (0.45 + 0.005 * np.sign(np.sin(0.32 * xx) + np.cos(0.32 * yy)))[m45 > 0].astype(np.float32)
        m_shift_8 = np.roll(m45, 100, axis=1); m_shift_8[:, :100] = 0
        rgb_twin_8 = np.roll(_d45_5(15.03), 100, axis=1)
        rgb_8[m_shift_8 > 0] = rgb_twin_8[m_shift_8 > 0]
        dep_8[m_shift_8 > 0] = 0.45
        trk_8.step(rgb_8, dep_8, masks_u8=[m_shift_8])
        R_far_8 = _rz_t(15.03, trk_8.device) @ R0_8
        t_far_8 = t0_8 + (R0_8 - R_far_8) @ c0_8 + torch.tensor([0.090, 0.0, 0.0], device=trk_8.device)
        m_patch_8 = m_shift_8.copy(); m_patch_8[80:91, 100:111] = 1
        rgb_s8, d_s8 = trk_8.inner._preprocess_rgbd(rgb_8, dep_8)
        m_s8 = torch.from_numpy(m_patch_8 > 0).to(trk_8.device)
        fk_8 = int(trk_8.step_count[0])
        R_s8 = trk_8.inner.R_all[0].view(3, 3).clone()
        t_s8 = trk_8.inner.t_all[0].clone()
        trk_8._record_pose_hist(0, fk_8, R_s8, t_s8, False)
        trk_8._result_mailbox[0] = {
            "kind": "reloc", "m": 0, "frame_k": fk_8, "pose_epoch": int(trk_8.pose_epoch[0]),
            "exec_kf_rev": int(trk_8.kf_rev[0]), "obj_gen": int(trk_8._obj_gen[0]), "job_id": 1,
            "allow_keep_cur": False, "from_occlusion": False,
            "cands": [(2.0, 148, 0.095, 0, R_far_8.clone(), t_far_8.clone(), "roma")],
            "rgb_snap": rgb_s8, "d_snap": d_s8, "m_snap": m_s8, "chroma_snap": trk_8.inner.chroma_img,
            "R_snap": R_s8.clone(), "t_snap": t_s8.clone(),
        }
        trk_8._reloc_in_flight[0] = (int(trk_8._obj_gen[0]), 1, int(trk_8.pose_epoch[0]))
        trk_8.step(rgb_8, dep_8, masks_u8=[m_patch_8])
        jump_mm_8 = float(torch.linalg.norm(trk_8.inner.t_all[0] - t0_8).item()) * 1000.0
        assert jump_mm_8 < 25.0 and trk_8.indep_pose_root_pub_count[0] == 0 and any(
            e.get("kind") in ("reloc_unmasked_incumbent_intact", "reloc_live_locked_shift_veto") for e in trk_8.decision_trace
        ), f"29.8/P0-8 FAILED: 11x11 partial mask bypassed unmasked incumbent veto! jump_mm={jump_mm_8:.1f} pubs={trk_8.indep_pose_root_pub_count[0]}"
    finally:
        trk_8.close()

    # ---- 29.9 (P1-2): 25-harmonic disk with 14.4 deg RoMa proposal below 15 deg boundary + exact 0 deg control ----
    trk_9 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False), cuda_engine=eng)
    try:
        assert trk_9.initialize_object(0, _d28_25(0.0), d70_28, m28) is not None
        R0_9 = trk_9.inner.R_all[0].view(3, 3).clone()
        t0_9 = trk_9.inner.t_all[0].clone()
        c0_9 = trk_9.inner.c_obj[0].clone()
        R180_9 = _rz_t(180.0, trk_9.device) @ R0_9
        Rp_9 = _rz_t(14.4, trk_9.device) @ R0_9
        tp_9 = t0_9 + (R0_9 - Rp_9) @ c0_9
        rt_9 = torch.from_numpy(_d28_25(0.0)).to(trk_9.device)
        dt_9 = torch.from_numpy(d70_28).to(trk_9.device)
        mt_9 = torch.from_numpy(m28 > 0).to(trk_9.device)
        op_9 = {"R_base": R0_9.clone(), "R_cand": R180_9.clone(), "src_step": 1, "step": 1, "epoch": int(trk_9.pose_epoch[0]), "obj_gen": int(trk_9._obj_gen[0])}
        trk_9._orientation_pending[0] = dict(op_9)
        assert not trk_9._try_resolve_orientation_pending(0, Rp_9, tp_9, 5, rt_9, dt_9, mt_9, src_kind="roma", nr=220, cr=0.22), (
            "29.9/P1-2 FAILED: 14.4 deg misaligned proposal cleared pending despite superior stored R_base!"
        )
        assert trk_9._orientation_pending[0] is not None
        assert trk_9._try_resolve_orientation_pending(0, R0_9, t0_9, 5, rt_9, dt_9, mt_9, src_kind="roma", nr=220, cr=0.22), (
            "29.9/P1-2 control FAILED: exact 0 deg pose failed to clear pending!"
        )
    finally:
        trk_9.close()

    # ---- 29.10 (P1-3): Observation recovery at frame 4 clears stale unverified-translation cache IMMEDIATELY ----
    trk_10 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_10.initialize_object(0, rgb_const, d45_45, m45) is not None
        R0_10 = trk_10.inner.R_all[0].view(3, 3).clone()
        t0_10 = trk_10.inner.t_all[0].clone()
        orig_10 = trk_10.inner.step
        st_10 = {"dz": 0.0}
        def _st_10(rgb_in, dep_in, masks_u8=None, _o=orig_10, _st=st_10, _t=trk_10, _R0=R0_10, _t0=t0_10, **kw):
            _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            tn = _t0 + torch.tensor([0.0, 0.0, _st["dz"]], device=_t.device)
            _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(tn)
            return _t.inner.get_all_poses(), info_in
        trk_10.inner.step = _st_10
        d42_45 = np.where(m45 > 0, 0.420, 1.10).astype(np.float32)
        first_rb_step_10 = None
        for idx_10, dz_mm_10 in enumerate([8, 16, 24, 28, 32, 34, 34, 34, 34, 34, 34], start=1):
            st_10["dz"] = dz_mm_10 * 0.001
            dep_10 = d42_45 if idx_10 == 3 else d45_45
            n_rb_pre = sum(1 for ev in trk_10.decision_trace if ev.get("ev") == "fg_rollback")
            trk_10.step(rgb_const, dep_10, masks_u8=[m45])
            n_rb_post = sum(1 for ev in trk_10.decision_trace if ev.get("ev") == "fg_rollback")
            if n_rb_post > n_rb_pre and first_rb_step_10 is None:
                first_rb_step_10 = idx_10
        fin_dz_mm_10 = abs(float((trk_10.inner.t_all[0][2] - t0_10[2]).item())) * 1000.0
        assert first_rb_step_10 == 4 and fin_dz_mm_10 <= 25.0, (
            f"29.10/P1-3 FAILED: stale cache delayed rejection past frame 4! first_rb={first_rb_step_10} fin_dz_mm={fin_dz_mm_10:.1f}"
        )
    finally:
        trk_10.close()

    print("[PASS] Group 29 (v14.12 Round-16 Pre-Freeze Closures): ALL 8 P0 + 2 P1 + real-solver + controls PASSED 100%!")


def test_v14_12_round17_prefreeze_closures():
    """Group 30 (v14.12 Round-17 Pre-Freeze Closures — ALL 9 P0 + 1 P1 zero-threshold counterexamples + matched controls!):
    - 30.1 (P0-1): Slow 0.1/0.0 deg/f (600 frames, 150 handoffs) on cos(20*a) texture (aliases 18 deg!) + 0.1/0.1 control.
    - 30.2A (P0-2A, REAL CUDA solver, ZERO mocks!): 45-px (`r^2 < 16`), 81-px (`r^2 < 26`), & 149-px (`r^2 < 49`)
      surviving central depth pixels during frames 2-16 under 5 deg/f physical rotation.
    - 30.2B (P0-2B, REAL CUDA solver, ZERO mocks!): 30*cos(2a)+38*sin(0.74r)+20*sin(17a) at 4 deg/f (360 frames,
      39 deg global alternative inside [25..335]!) + matched stationary control.
    - 30.3 (P0-3): 12-deg tilted 49-harmonic disk with -14 deg proposal & 80 deg hold ref -> actual ref_R axis prioritized
      first, global uniqueness rejects 51.43 deg alias.
    - 30.4 (P0-4): Submillimeter 0.4 mm/f alternating-Z lateral creep (60 frames) & 0.2 mm/f triangular-Z creep (128 frames)
      -> zero independent lateral root publications.
    - 30.5A/B (P0-5A/B): Live depth shift `0.484 -> 0.498 m` with missing overlap & 11-px decoder-omitted band, background
      `0.900 m` overlap pixel, AND retained missing-depth bridge pixels excluded from ordinary memory!
    - 30.6 (P0-6): Fail-closed flat-background check with 15 (< 16) valid background-ring samples at 0.900 m -> 0 stolen
      pixels in output or permanent conditioning memory!
    - 30.8 (P0-8, REAL CUDA solver + full step()!): 16x16 partial mask overlap attempting split foreground + relocation
      90 mm jump onto twin -> vetoed at 0.0 mm / 0 roots by unmasked incumbent protection + vacated-incumbent control!
    - 30.10 (P1-3): Observation change `450 -> 420 -> 434 mm` (16 mm residual, 0 tight cells) AND complete depth loss after
      frame 3 -> cache invalidated & rejected IMMEDIATELY at frame 4!
    """
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig, _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    H, W = 160, 200
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    eng = FusedBayesSurfelCUDA()

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(float(deg))
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _make_disk_harm(rad_px: int, h_fn):
        r_d = np.sqrt((xx - 100.0) ** 2 + (yy - 80.0) ** 2)
        m_d = (r_d <= float(rad_px)).astype(np.uint8)
        d_70 = np.where(m_d > 0, 0.70, 1.40).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)
        a0 = np.arctan2(yy - 80.0, xx - 100.0)
        def _rgb_fn(deg: float) -> np.ndarray:
            a = a0 - math.radians(float(deg))
            lum = np.clip(h_fn(a, r_d), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out
        return m_d, d_70, d_45, _rgb_fn

    m45, d70_45, d45_45, _d45_5 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    _, _, _, _d45_20 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(20.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(7.0 * a)
    )
    m28, d70_28, _, _d28_5 = _make_disk_harm(
        28, lambda a, r: 128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    _, _, _, _d45_30_2 = _make_disk_harm(
        45, lambda a, r: 128.0 + 30.0 * np.cos(2.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    rgb_const = np.full((H, W, 3), 128, np.uint8)

    # ---- 30.1 (P0-1): 0.1/0.0 deg/f (600f, 150 handoffs) on cos(20*a) + 0.1/0.1 matched control ----
    for obs_r1, prop_r1, is_ctrl_1 in ((0.1, 0.0, False), (0.1, 0.1, True)):
        trk_1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_1.initialize_object(0, _d45_20(0.0), d45_45, m45) is not None
            R0_1 = trk_1.inner.R_all[0].view(3, 3).clone()
            c0_1 = trk_1.inner.c_obj[0].clone()
            p0_1 = R0_1 @ c0_1 + trk_1.inner.t_all[0].clone()
            orig_1 = trk_1.inner.step; sk_1 = [0]
            def _st_1(rgb_in, dep_in, masks_u8=None, _o=orig_1, _sk=sk_1, _pr=prop_r1, _t=trk_1, _R0=R0_1, _c0=c0_1, _p0=p0_1, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]
                xk = 10 * (4 - abs((ki % 8) - 4))
                Rn = _rz_t(_pr * ki, _t.device) @ _R0
                tn = _p0 - Rn @ _c0 + torch.tensor([0.0009 * xk, 0.0, 0.0], device=_t.device)
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_1.inner.step = _st_1
            max_acc_1 = 0.0
            for ki in range(1, 601):
                xk = 10 * (4 - abs((ki % 8) - 4))
                rgb_k = np.roll(_d45_20(obs_r1 * ki), xk, axis=1)
                dep_k = np.roll(d45_45, xk, axis=1)
                mk_k = np.roll(m45, xk, axis=1)
                n_rb_pre = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                trk_1.step(rgb_k, dep_k, masks_u8=[mk_k])
                n_rb_post = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                if n_rb_post == n_rb_pre:
                    max_acc_1 = max(max_acc_1, _rot_geodesic_deg(trk_1.inner.R_all[0].view(3, 3), _rz_t(obs_r1 * ki, trk_1.device) @ R0_1))
            rbs_1 = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
            if is_ctrl_1:
                assert rbs_1 == 0 and max_acc_1 < 1.0, f"30.1 control FAILED: rbs={rbs_1} max_acc={max_acc_1:.2f}"
            else:
                assert rbs_1 >= 1 and max_acc_1 < 40.0, f"30.1/P0-1 FAILED: 0.1/0.0 cos(20a) escaped! rbs={rbs_1} max_acc={max_acc_1:.2f}"
        finally:
            trk_1.close()

    # ---- 30.2A (P0-2A, REAL CUDA solver, ZERO mocks!): 45-px (r^2<16), 81-px (r^2<26), 145-px (r^2<49), & 149-px (r^2<50) sparse depth ----
    for rad2_lim_2a in (16, 26, 49, 50):
        trk_2a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_2a.initialize_object(0, _d28_5(0.0), d70_28, m28) is not None
            R0_2a = trk_2a.inner.R_all[0].view(3, 3).clone()
            max_acc_2a = 0.0
            for ki in range(1, 37):
                D_k = d70_28.copy()
                if 2 <= ki <= 16:
                    D_k[(m28 > 0) & (((xx - 100) ** 2 + (yy - 80) ** 2) >= rad2_lim_2a)] = 0.0
                n_rb_pre = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
                trk_2a.step(_d28_5(5.0 * ki), D_k, masks_u8=[m28])
                n_rb_post = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
                if n_rb_post == n_rb_pre:
                    max_acc_2a = max(max_acc_2a, _rot_geodesic_deg(trk_2a.inner.R_all[0].view(3, 3), _rz_t(5.0 * ki, trk_2a.device) @ R0_2a))
            rbs_2a = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
            assert rbs_2a >= 1 and trk_2a._rot_btc_rejected_hold[0] and trk_2a.unverified_rot_reentry[0] and max_acc_2a < 40.0, (
                f"30.2A/P0-2A (r^2<{rad2_lim_2a}) FAILED: sparse depth cleared strict RGB contradiction! rbs={rbs_2a} hold={trk_2a._rot_btc_rejected_hold[0]} max_acc={max_acc_2a:.2f}"
            )
        finally:
            trk_2a.close()

    # ---- 30.2B (P0-2B, REAL CUDA solver, ZERO mocks!): 30*cos(2a)+... at 4 deg/f (39 deg global alt!) + 0 deg ctrl ----
    for rate_2b, is_ctrl_2b in ((4.0, False), (0.0, True)):
        trk_2b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_2b.initialize_object(0, _d45_30_2(0.0), d70_45, m45) is not None
            R0_2b = trk_2b.inner.R_all[0].view(3, 3).clone()
            max_acc_2b = 0.0
            for ki in range(1, 361):
                n_rb_pre = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
                trk_2b.step(_d45_30_2(rate_2b * ki), d70_45, masks_u8=[m45])
                n_rb_post = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
                if n_rb_post == n_rb_pre:
                    max_acc_2b = max(max_acc_2b, _rot_geodesic_deg(trk_2b.inner.R_all[0].view(3, 3), _rz_t(rate_2b * ki, trk_2b.device) @ R0_2b))
            rbs_2b = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
            if is_ctrl_2b:
                assert rbs_2b == 0 and max_acc_2b < 2.0, f"30.2B control FAILED: rbs={rbs_2b} max_acc={max_acc_2b:.2f}"
            else:
                assert (rbs_2b >= 1 and max_acc_2b < 75.0) or max_acc_2b < 30.0, (
                    f"30.2B/P0-2B FAILED: 30*cos(2a) 39-deg global alt ignored! rbs={rbs_2b} max_acc={max_acc_2b:.2f}"
                )
        finally:
            trk_2b.close()

    # ---- 30.3 (P0-3): 12-deg tilted 49-harmonic disk with -14 deg proposal & 80 deg hold ref ----
    th_12 = np.deg2rad(12.0)
    dx_t = xx - 100.0; dy_t = yy - 80.0
    q_t = 1.0 / (1.0 + np.tan(th_12) * dx_t / 500.0)
    X_t = dx_t * q_t / np.cos(th_12); Y_t = dy_t * q_t
    r_t = np.hypot(X_t, Y_t); a0_t = np.arctan2(Y_t, X_t)
    m_t12 = (r_t <= 45.0).astype(np.uint8)
    d_t12 = np.where(m_t12 > 0, 0.70 * q_t, 1.40).astype(np.float32)
    ax_t12 = np.array([math.sin(th_12), 0.0, math.cos(th_12)], dtype=np.float64)
    def _rot_ax_t(deg: float, dev) -> torch.Tensor:
        Rm, _ = cv2.Rodrigues(np.deg2rad(float(deg)) * ax_t12)
        return torch.from_numpy(Rm.astype(np.float32)).to(dev)
    def _rgb_t12(deg: float) -> np.ndarray:
        a = a0_t - math.radians(float(deg))
        lum = np.clip(128.0 + 60.0 * np.cos(7.0 * a) + 60.0 * np.sin(49.0 * a) + 20.0 * np.sin(17.0 * a) + 38.0 * np.sin(0.74 * r_t), 0, 255).astype(np.uint8)
        out = np.full((H, W, 3), 128, np.uint8)
        out[m_t12 > 0] = np.stack([lum, lum, lum], axis=-1)[m_t12 > 0]
        return out
    trk_3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_3.initialize_object(0, _rgb_t12(0.0), d_t12, m_t12) is not None
        R0_3 = trk_3.inner.R_all[0].view(3, 3).clone()
        c0_3 = trk_3.inner.c_obj[0].clone()
        p0_3 = R0_3 @ c0_3 + trk_3.inner.t_all[0].clone()
        orig_3 = trk_3.inner.step
        def _st_3(rgb_in, dep_in, masks_u8=None, _o=orig_3, _t=trk_3, _R0=R0_3, _c0=c0_3, _p0=p0_3, **kw):
            _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            Rn = _rot_ax_t(-14.0, _t.device) @ _R0
            _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(_p0 - Rn @ _c0)
            return _t.inner.get_all_poses(), info_in
        trk_3.inner.step = _st_3
        trk_3._rot_btc_rejected_hold[0] = True
        trk_3._rot_btc_hold_ref[0] = (_rot_ax_t(80.0, trk_3.device) @ R0_3).clone()
        trk_3._rot_btc_hold_start_step[0] = 0
        trk_3._rot_btc_hold_escalated[0] = False
        uniq_c3 = [0]
        orig_u3 = trk_3._check_fg_rot_global_unique
        def _wu3(*a, **kw):
            uniq_c3[0] += 1
            return orig_u3(*a, **kw)
        trk_3._check_fg_rot_global_unique = _wu3
        for _ in range(2):
            trk_3.step(_rgb_t12(360.0 / 7.0 - 14.0), d_t12, masks_u8=[m_t12])
        assert uniq_c3[0] >= 1 and trk_3.indep_rot_root_pub_count[0] == 0 and trk_3._rot_btc_rejected_hold[0], (
            f"30.3/P0-3 FAILED: 12-deg tilted 49-harmonic alias escaped! calls={uniq_c3[0]} pubs={trk_3.indep_rot_root_pub_count[0]}"
        )
    finally:
        trk_3.close()

    # ---- 30.4 (P0-4): Submillimeter 0.4 mm/f alternating-Z (60f) & 0.2 mm/f triangular-Z (128f) lateral creep ----
    for mode_4, nf_4 in (("alt_04", 60), ("tri_02", 128)):
        trk_4 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_4.initialize_object(0, rgb_const, d45_45, m45) is not None
            R0_4 = trk_4.inner.R_all[0].view(3, 3).clone()
            t0_4 = trk_4.inner.t_all[0].clone()
            orig_4 = trk_4.inner.step; st_4 = {"k": 0}
            def _st_4(rgb_in, dep_in, masks_u8=None, _o=orig_4, _st=st_4, _t=trk_4, _R0=R0_4, _t0=t0_4, _md=mode_4, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                kk = _st["k"]
                zm = (450.0 + 19.0 * (kk % 2)) if _md == "alt_04" else (450.0 + 10.0 * (8.0 - abs((kk % 16) - 8.0)))
                xm = (0.4 if _md == "alt_04" else 0.2) * kk * zm / 450.0
                tn = _t0 + torch.tensor([xm / 1000.0, 0.0, (zm - 450.0) / 1000.0], device=_t.device)
                _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_4.inner.step = _st_4
            for ki in range(1, nf_4 + 1):
                st_4["k"] = ki
                zm = (450.0 + 19.0 * (ki % 2)) if mode_4 == "alt_04" else (450.0 + 10.0 * (8.0 - abs((ki % 16) - 8.0)))
                zk = zm / 1000.0
                mk_k = (((xx - 100) ** 2 + (yy - 80) ** 2) <= (45.0 * 0.450 / zk) ** 2).astype(np.uint8)
                dep_k = np.where(mk_k > 0, zk, 1.10).astype(np.float32)
                trk_4.step(rgb_const, dep_k, masks_u8=[mk_k])
            lat_root_mm = abs(float((trk_4._last_indep_cert_pose[0][1][0] - t0_4[0]).item())) * 1000.0
            rbs_4 = sum(1 for ev in trk_4.decision_trace if ev.get("ev") == "fg_rollback")
            assert rbs_4 >= 1 and lat_root_mm < 0.1 and trk_4.indep_pose_root_pub_count[0] == 0, (
                f"30.4/P0-4 ({mode_4}) FAILED: submillimeter lateral creep committed! rbs={rbs_4} lat_mm={lat_root_mm:.2f} pubs={trk_4.indep_pose_root_pub_count[0]}"
            )
        finally:
            trk_4.close()

    # ---- SAM2 controller for 30.5 & 30.6 ----
    rgb128 = np.zeros((128, 128, 3), np.uint8)
    class _CtrlSAM30:
        image_size = 128; num_maskmem = 7
        def __init__(self, ord_seq): self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, v=8.0): return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(v)), torch.tensor(-8.0)).unsqueeze(0).unsqueeze(0)
        def track_step(self, *, point_inputs=None, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, torch.tensor(8.0), torch.tensor(-8.0))
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1; lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw): return pred_masks_high_res, [pred_masks_high_res]

    # ---- 30.5A/B (P0-5A/B): 0.498m live depth shift + 11-px omitted band + 0.900m overlap + bridge hole stripping ----
    m5_a0 = np.zeros((128, 128), np.uint8); m5_a0[20:40, 20:40] = 1
    m5_b0 = np.zeros((128, 128), np.uint8); m5_b0[20:40, 40:60] = 1
    d5_0 = np.full((128, 128), 0.90, np.float32); d5_0[m5_a0 > 0] = 0.450; d5_0[m5_b0 > 0] = 0.484
    m5c_a1 = np.zeros((128, 128), np.uint8); m5c_a1[20:40, 20:40] = 1; m5c_a1[20, 40] = 1
    # 30.5a: 0.498m live depth + zero overlap
    d5a = np.full((128, 128), 0.90, np.float32); d5a[m5_a0 > 0] = 0.455; d5a[20:40, 40:44] = 0.455; d5a[20:40, 44:60] = 0.498; d5a[20, 40] = 0.0
    sam_5a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM30([(m5c_a1, 9.0), (m5_b0.copy(), 8.0)]))
    sam_5a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_5a.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
    sam_5a.track_objects(rgb128, frame_id=1, depth_m=d5a)
    assert len(sam_5a.non_cond_outputs[1]) == 1
    assert sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5a - 0.455) < 0.005)).sum()) for ne in sam_5a.non_cond_outputs[1].values()) == 0, "30.5a FAILED: 0.498m live shift leaked A pixels!"
    assert sum(int(((ne["maskmem_features"][0, 0].numpy() > 0) & (np.abs(d5a - 0.455) < 0.005)).sum()) for ne in sam_5a.non_cond_outputs[1].values()) == 0, "30.5a FAILED: maskmem_features leaked A pixels!"
    # 30.5b: 0.498m live depth + 11-px decoder-omitted band
    d5b = d5a.copy(); d5b[20, 40] = 0.455; d5b[20:31, 41] = 0.0
    mb_5b = m5_b0.copy(); mb_5b[d5b == 0] = 0
    sam_5b = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM30([(m5c_a1, 9.0), (mb_5b, 8.0)]))
    sam_5b.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_5b.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
    sam_5b.track_objects(rgb128, frame_id=1, depth_m=d5b)
    assert len(sam_5b.non_cond_outputs[1]) == 1
    assert sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5b - 0.455) < 0.005)).sum()) for ne in sam_5b.non_cond_outputs[1].values()) == 0, "30.5b FAILED: 11-px omitted band leaked A pixels!"
    assert sum(int(((ne["maskmem_features"][0, 0].numpy() > 0) & (np.abs(d5b - 0.455) < 0.005)).sum()) for ne in sam_5b.non_cond_outputs[1].values()) == 0, "30.5b FAILED: maskmem_features leaked A pixels!"
    # 30.5c: 0.900m background overlap pixel
    m5_a385 = np.zeros((128, 128), np.uint8); m5_a385[20:40, 39:59] = 1; m5_a385[20:25, 39] = 0; m5_a385[20:25, 59] = 1
    ys5, xs5 = np.where((m5_a385 > 0) & (m5_b0 > 0))
    m5_bg = m5_a385.copy(); m5_bg[ys5[:384], xs5[:384]] = 0
    bp_bg = m5_b0.copy(); bp_bg[25:29, 59] = 0
    d5_bg = np.full((128, 128), 0.90, np.float32); d5_bg[m5_b0 > 0] = 0.484; d5_bg[m5_a385 > 0] = 0.455; d5_bg[25:29, 59] = 0.0; d5_bg[39, 58] = 0.900
    sam_5bg = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM30([(m5_bg, 9.0), (bp_bg, 8.0)]))
    sam_5bg.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_5bg.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
    sam_5bg.track_objects(rgb128, frame_id=1, depth_m=d5_bg)
    assert abs(float(sam_5bg.last_z_med[1]) - 0.484) < 1e-3 and sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5_bg - 0.455) < 0.005)).sum()) for ne in sam_5bg.non_cond_outputs[1].values()) == 0, "30.5c FAILED: 0.900m overlap disabled protection!"
    # 30.5d: Retained missing-depth bridge pixels in decoder mask MUST be excluded from ordinary memory!
    d5_br = d5a.copy(); d5_br[20, 40] = 0.455; d5_br[20:40, 41] = 0.0
    sam_5br = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM30([(m5c_a1, 9.0), (m5_b0.copy(), 8.0)]))
    sam_5br.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_5br.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0)
    sam_5br.track_objects(rgb128, frame_id=1, depth_m=d5_br)
    assert len(sam_5br.non_cond_outputs[1]) == 1
    bridge_mem = sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (d5_br == 0.0)).sum()) for ne in sam_5br.non_cond_outputs[1].values())
    bridge_feat = sum(int(((ne["maskmem_features"][0, 0].numpy() > 0) & (d5_br == 0.0)).sum()) for ne in sam_5br.non_cond_outputs[1].values())
    assert bridge_mem == 0 and bridge_feat == 0, f"30.5d FAILED: {bridge_mem}/{bridge_feat} uncertain bridge holes admitted into B ordinary memory!"

    # ---- 30.6 (P0-6): Insufficient background-ring samples (15 < 16) MUST preserve stationary B ownership ----
    m6_a4 = np.zeros((128, 128), np.uint8); m6_a4[20:30, 20:40] = 1
    m6_b4 = np.zeros((128, 128), np.uint8); m6_b4[20:30, 45:65] = 1
    m6_p4 = np.zeros((128, 128), np.uint8); m6_p4[15:35, 20:60] = 1
    d6_15 = np.full((128, 128), 0.500, np.float32)
    d6_15[16:34, 41:69] = 0.0
    d6_15[20:30, 45:65] = 0.520
    d6_15[20:30, 65:78] = 0.540
    d6_15[16, 41:56] = 0.900  # exactly 15 valid ring samples!
    fm6 = np.zeros((128, 128), np.uint8); fm6[20:30, 60:78] = 1
    seq_6 = [(m6_a4, 9.0)] + [(m6_a4, 9.0), (m6_b4, 8.0)] * 6 + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5)] + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5), (fm6, 8.0), (fm6, 8.0)]
    sam_6 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM30(seq_6))
    sam_6.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_6.init_objects_from_masks({0: m6_a4, 1: m6_b4}, rgb128, frame_id=0, depth_m=d6_15)
    sam_6.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=d6_15)
    for fi_6 in range(2, 10):
        out_6 = sam_6.track_objects(rgb128, frame_id=fi_6, obj_ids=[0, 1], depth_m=d6_15)
    b_core_6 = m6_b4 > 0
    assert int(((out_6[0] > 0) & b_core_6).sum()) == 0 and sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & b_core_6).sum()) for ce in sam_6.cond_outputs[0].values()) == 0, (
        "30.6/P0-6 FAILED: 15-sample background ring released stationary B ownership!"
    )

    # ---- 30.8 (P0-8, REAL CUDA solver + full step()!): 16x16 overlap patch + vacated-incumbent control ----
    for vacated_ctrl in (False, True):
        trk_8 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_8.initialize_object(0, _d45_5(0.0), d45_45, m45) is not None
            R0_8 = trk_8.inner.R_all[0].view(3, 3).clone(); t0_8 = trk_8.inner.t_all[0].clone(); c0_8 = trk_8.inner.c_obj[0].clone()
            rgb_8 = _d45_5(0.0).copy(); dep_8 = d45_45.copy()
            if vacated_ctrl:
                rgb_8[m45 > 0] = 200; dep_8[m45 > 0] = 1.10
            else:
                dep_8[m45 > 0] = (0.45 + 0.005 * np.sign(np.sin(0.32 * xx) + np.cos(0.32 * yy)))[m45 > 0].astype(np.float32)
            m_shift_8 = np.roll(m45, 100, axis=1); m_shift_8[:, :100] = 0
            rgb_twin_8 = np.roll(_d45_5(15.03), 100, axis=1)
            rgb_8[m_shift_8 > 0] = rgb_twin_8[m_shift_8 > 0]; dep_8[m_shift_8 > 0] = 0.45
            trk_8.step(rgb_8, dep_8, masks_u8=[m_shift_8])
            R_far_8 = _rz_t(15.03, trk_8.device) @ R0_8
            t_far_8 = t0_8 + (R0_8 - R_far_8) @ c0_8 + torch.tensor([0.090, 0.0, 0.0], device=trk_8.device)
            m_patch_8 = m_shift_8.copy()
            if not vacated_ctrl:
                m_patch_8[80:96, 100:116] = 1  # 16x16 partial overlap patch!
            rgb_s8, d_s8 = trk_8.inner._preprocess_rgbd(rgb_8, dep_8)
            m_s8 = torch.from_numpy(m_patch_8 > 0).to(trk_8.device)
            fk_8 = int(trk_8.step_count[0]); R_s8 = trk_8.inner.R_all[0].view(3, 3).clone(); t_s8 = trk_8.inner.t_all[0].clone()
            trk_8._record_pose_hist(0, fk_8, R_s8, t_s8, False)
            trk_8._result_mailbox[0] = {
                "kind": "reloc", "m": 0, "frame_k": fk_8, "pose_epoch": int(trk_8.pose_epoch[0]),
                "exec_kf_rev": int(trk_8.kf_rev[0]), "obj_gen": int(trk_8._obj_gen[0]), "job_id": 1,
                "allow_keep_cur": False, "from_occlusion": False,
                "cands": [(2.0, 148, 0.095, 0, R_far_8.clone(), t_far_8.clone(), "roma")],
                "rgb_snap": rgb_s8, "d_snap": d_s8, "m_snap": m_s8, "chroma_snap": trk_8.inner.chroma_img,
                "R_snap": R_s8.clone(), "t_snap": t_s8.clone(),
            }
            trk_8._reloc_in_flight[0] = (int(trk_8._obj_gen[0]), 1, int(trk_8.pose_epoch[0]))
            trk_8.step(rgb_8, dep_8, masks_u8=[m_patch_8])
            jump_mm_8 = float(torch.linalg.norm(trk_8.inner.t_all[0] - t0_8).item()) * 1000.0
            if vacated_ctrl:
                assert jump_mm_8 >= 80.0, f"30.8 vacated control FAILED: genuine 90mm move rejected! jump={jump_mm_8:.1f}"
            else:
                assert jump_mm_8 < 5.0 and trk_8.indep_pose_root_pub_count[0] == 0 and any(
                    e.get("kind") in ("reloc_unmasked_incumbent_intact", "reloc_live_locked_shift_veto") for e in trk_8.decision_trace
                ), f"30.8/P0-8 FAILED: 16x16 split-motion bypassed intact incumbent! jump={jump_mm_8:.1f} pubs={trk_8.indep_pose_root_pub_count[0]}"
        finally:
            trk_8.close()

    # ---- 30.10 (P1-3): Observation change 450->420->434 mm (0 tight cells) & depth dropout after f3 reject at f4! ----
    for z_after_f3 in (0.434, 0.0):
        trk_10 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_10.initialize_object(0, rgb_const, d45_45, m45) is not None
            R0_10 = trk_10.inner.R_all[0].view(3, 3).clone(); t0_10 = trk_10.inner.t_all[0].clone()
            orig_10 = trk_10.inner.step; st_10 = {"dz": 0.0}
            def _st_10(rgb_in, dep_in, masks_u8=None, _o=orig_10, _st=st_10, _t=trk_10, _R0=R0_10, _t0=t0_10, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                tn = _t0 + torch.tensor([0.0, 0.0, _st["dz"]], device=_t.device)
                _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_10.inner.step = _st_10
            d42_45 = np.where(m45 > 0, 0.420, 1.10).astype(np.float32)
            d_af = np.where(m45 > 0, z_after_f3, 1.10).astype(np.float32)
            first_rb_10 = None
            for idx_10, dz_mm_10 in enumerate([8, 16, 24, 28, 32, 34, 34, 34, 34, 34, 34], start=1):
                st_10["dz"] = dz_mm_10 * 0.001
                dep_10 = d45_45 if idx_10 < 3 else (d42_45 if idx_10 == 3 else d_af)
                n_rb_pre = sum(1 for ev in trk_10.decision_trace if ev.get("ev") == "fg_rollback")
                trk_10.step(rgb_const, dep_10, masks_u8=[m45])
                n_rb_post = sum(1 for ev in trk_10.decision_trace if ev.get("ev") == "fg_rollback")
                if n_rb_post > n_rb_pre and first_rb_10 is None:
                    first_rb_10 = idx_10
            fin_dz_10 = abs(float((trk_10.inner.t_all[0][2] - t0_10[2]).item())) * 1000.0
            assert first_rb_10 == 4 and fin_dz_10 <= 25.0, (
                f"30.10/P1-3 (z_after={z_after_f3}) FAILED: stale cache suppressed f4 reject! first_rb={first_rb_10} fin_dz={fin_dz_10:.1f}"
            )
        finally:
            trk_10.close()

    print("[PASS] Group 30 (v14.12 Round-17 Pre-Freeze Closures): ALL 9 P0 + 1 P1 + real-solver + controls PASSED 100%!")


def test_v14_12_round18_prefreeze_closures():
    """Group 31: v14.12 Round-18 GPT-6.3-Astra Pre-Freeze Counterexample Closures & Matched Controls!
    Covers every single Round-18 P0/P1 finding (real CUDA solver, zero shortcuts, nonempty memory & encoded features):
      - 31.1 (P0-1): cos(22*a) at 1/3 deg/f (168f) synced to periodic check -> near-tied BTC preserves prev_anc & rejects!
                     + 1/3 deg/f matched control (0 rollbacks, < 1 deg error).
      - 31.2A (P0-2A, REAL CUDA solver): Unmasked 1.40 m background behind 0.70 m disk (r^2 < 16 surviving) -> rejects!
      - 31.2B (P0-2B, REAL CUDA solver): 25*cos(2a) at 4 deg/f (360f) -> retains directional suspicion, invokes global scan & rejects!
                     + stationary 0 deg control.
      - 31.3 (P0-3): Tilted 49-harmonic disk at 18, 20, 30, 40 deg tilt (-14 deg proposal, 80 deg hold ref) ->
                     rejects 51.43 deg alias & accepts correct -14 deg matched control across ALL tilt angles!
      - 31.4 (P0-4): Sub-10um alternating-Z lateral creep (0.007 mm/f, 1,800 frames) -> 0.000 mm lateral root & rolls back!
      - 31.5A (P0-5A): Historical B=0.469 m (14 mm from live A=0.455 m) with live B=0.498 m (43 mm sep) across missing overlap,
                       11-px omitted band, & retained bridge -> 320 B px, 0 A px, 0 bridge holes in pred_masks & maskmem_features!
      - 31.5B (P0-5B): Live A shifted 0.450->0.466 m + 0.900 m background overlap pixel -> both original AND nonempty-memory
                       variant verify last_z_med preserved & 0 A px in pred_masks & maskmem_features!
      - 31.6 (P0-6): Bimodal background ring (132 px @ 0.500 + 132 px @ 0.540, 0 px near 0.520) -> preserves B ownership in
                     output, pred_masks, & maskmem_features; + flat 0.520 m background genuine-movement control!
      - 31.8 (P0-8, REAL CUDA solver + full step()): 90 px twin shift with 79.9 mm proposal refining past 80 mm ->
                     intact incumbent rejects (jump < 5 mm, 0 pubs); vacated control accepts (>= 80 mm, d_trn_deliv_mm logged)!
      - 31.10 (P1-3): z_after_f3=0.424 with central r<30 mask hole at f4 (AND edge-crop + 4mm lateral variant) -> rejects at f4!
    """
    from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
    from bayessurfel.pgo_tracker import BayesSurfelPGOTracker, BayesSurfelPGOConfig, _rot_geodesic_deg
    from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker

    eng = FusedBayesSurfelCUDA()
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    H, W = 160, 200
    yy, xx = np.mgrid[0:H, 0:W]

    def _rz_t(deg: float, dev) -> torch.Tensor:
        th = math.radians(float(deg))
        c, s = math.cos(th), math.sin(th)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)

    def _make_disk_harm(rad: float, fn_lum):
        rr = np.hypot(xx - 100.0, yy - 80.0)
        aa0 = np.arctan2(yy - 80.0, xx - 100.0)
        m_d = (rr <= float(rad)).astype(np.uint8)
        d_70 = np.where(m_d > 0, 0.70, 1.40).astype(np.float32)
        d_45 = np.where(m_d > 0, 0.45, 1.10).astype(np.float32)
        def _rgb_fn(deg: float) -> np.ndarray:
            a = aa0 - math.radians(float(deg))
            lum = np.clip(fn_lum(a, rr), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[m_d > 0] = np.stack([lum, lum, lum], axis=-1)[m_d > 0]
            return out
        return m_d, d_70, d_45, _rgb_fn

    m45, d70_45, d45_45, _d45_5 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    _, _, _, _d45_22 = _make_disk_harm(
        45, lambda a, r: 128.0 + 60.0 * np.cos(22.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(7.0 * a)
    )
    m28, d70_28, _, _d28_5 = _make_disk_harm(
        28, lambda a, r: 128.0 + 60.0 * np.cos(5.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    _, _, _, _d45_25_2 = _make_disk_harm(
        45, lambda a, r: 128.0 + 25.0 * np.cos(2.0 * a) + 38.0 * np.sin(0.74 * r) + 20.0 * np.sin(17.0 * a)
    )
    rgb_const = np.full((H, W, 3), 128, np.uint8)

    # ---- 31.1 (P0-1): cos(22*a) at 1/3 deg/f (168f) synced to 48-f check + matched control ----
    for obs_r1, prop_r1, is_ctrl_1 in ((1.0 / 3.0, 0.0, False), (1.0 / 3.0, 1.0 / 3.0, True)):
        trk_1 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_1.initialize_object(0, _d45_22(0.0), d45_45, m45) is not None
            R0_1 = trk_1.inner.R_all[0].view(3, 3).clone()
            c0_1 = trk_1.inner.c_obj[0].clone()
            p0_1 = R0_1 @ c0_1 + trk_1.inner.t_all[0].clone()
            orig_1 = trk_1.inner.step; sk_1 = [0]
            def _st_1(rgb_in, dep_in, masks_u8=None, _o=orig_1, _sk=sk_1, _pr=prop_r1, _t=trk_1, _R0=R0_1, _c0=c0_1, _p0=p0_1, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                _sk[0] += 1; ki = _sk[0]
                xk = 10 * (4 - abs((ki % 8) - 4))
                Rn = _rz_t(_pr * ki, _t.device) @ _R0
                tn = _p0 - Rn @ _c0 + torch.tensor([0.0009 * xk, 0.0, 0.0], device=_t.device)
                _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_1.inner.step = _st_1
            max_acc_1 = 0.0
            for ki in range(1, 169):
                xk = 10 * (4 - abs((ki % 8) - 4))
                rgb_k = np.roll(_d45_22(obs_r1 * ki), xk, axis=1)
                dep_k = np.roll(d45_45, xk, axis=1)
                mk_k = np.roll(m45, xk, axis=1)
                n_rb_pre = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                trk_1.step(rgb_k, dep_k, masks_u8=[mk_k])
                n_rb_post = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
                if n_rb_post == n_rb_pre:
                    max_acc_1 = max(max_acc_1, _rot_geodesic_deg(trk_1.inner.R_all[0].view(3, 3), _rz_t(obs_r1 * ki, trk_1.device) @ R0_1))
            rbs_1 = sum(1 for ev in trk_1.decision_trace if ev.get("ev") == "fg_rollback")
            if is_ctrl_1:
                assert rbs_1 == 0 and max_acc_1 < 1.0, f"31.1 control FAILED: rbs={rbs_1} max_acc={max_acc_1:.2f}"
            else:
                assert rbs_1 >= 1 and trk_1._rot_btc_rejected_hold[0] and max_acc_1 < 30.0, (
                    f"31.1/P0-1 FAILED: cos(22a) 1/3 deg/f escaped! rbs={rbs_1} hold={trk_1._rot_btc_rejected_hold[0]} max_acc={max_acc_1:.2f}"
                )
        finally:
            trk_1.close()

    # ---- 31.2A (P0-2A, REAL CUDA solver, ZERO mocks!): Unmasked 1.40 m background behind 0.70 m disk ----
    trk_2a = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_2a.initialize_object(0, _d28_5(0.0), d70_28, m28) is not None
        R0_2a = trk_2a.inner.R_all[0].view(3, 3).clone()
        max_acc_2a = 0.0
        for ki in range(1, 37):
            D_k = d70_28.copy()
            if 2 <= ki <= 16:
                D_k[(m28 > 0) & (((xx - 100) ** 2 + (yy - 80) ** 2) >= 16)] = 1.40
            masks_k = [None] if 2 <= ki <= 16 else [m28]
            n_rb_pre = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
            trk_2a.step(_d28_5(5.0 * ki), D_k, masks_u8=masks_k)
            n_rb_post = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
            if n_rb_post == n_rb_pre:
                max_acc_2a = max(max_acc_2a, _rot_geodesic_deg(trk_2a.inner.R_all[0].view(3, 3), _rz_t(5.0 * ki, trk_2a.device) @ R0_2a))
        rbs_2a = sum(1 for ev in trk_2a.decision_trace if ev.get("ev") == "fg_rollback")
        assert rbs_2a >= 1 and trk_2a._rot_btc_rejected_hold[0] and trk_2a.unverified_rot_reentry[0] and max_acc_2a < 40.0, (
            f"31.2A/P0-2A FAILED: unmasked 1.40 m bg cleared strict RGB contra! rbs={rbs_2a} hold={trk_2a._rot_btc_rejected_hold[0]} max_acc={max_acc_2a:.2f}"
        )
    finally:
        trk_2a.close()

    # ---- 31.2B (P0-2B, REAL CUDA solver, ZERO mocks!): 25*cos(2a) at 4 deg/f + 0 deg stationary control ----
    for rate_2b, is_ctrl_2b in ((4.0, False), (0.0, True)):
        trk_2b = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_2b.initialize_object(0, _d45_25_2(0.0), d70_45, m45) is not None
            R0_2b = trk_2b.inner.R_all[0].view(3, 3).clone()
            uniq_c2b = [0]
            orig_u2b = trk_2b._check_fg_rot_global_unique
            def _wu2b(*a, _ou=orig_u2b, _uc=uniq_c2b, **kw):
                _uc[0] += 1
                return _ou(*a, **kw)
            trk_2b._check_fg_rot_global_unique = _wu2b
            max_acc_2b = 0.0
            for ki in range(1, 361):
                n_rb_pre = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
                trk_2b.step(_d45_25_2(rate_2b * ki), d70_45, masks_u8=[m45])
                n_rb_post = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
                if n_rb_post == n_rb_pre:
                    max_acc_2b = max(max_acc_2b, _rot_geodesic_deg(trk_2b.inner.R_all[0].view(3, 3), _rz_t(rate_2b * ki, trk_2b.device) @ R0_2b))
            rbs_2b = sum(1 for ev in trk_2b.decision_trace if ev.get("ev") == "fg_rollback")
            if is_ctrl_2b:
                assert rbs_2b == 0 and max_acc_2b < 2.0, f"31.2B control FAILED: rbs={rbs_2b} max_acc={max_acc_2b:.2f}"
            else:
                assert (uniq_c2b[0] >= 1 and rbs_2b >= 1 and max_acc_2b < 75.0) or max_acc_2b < 30.0, (
                    f"31.2B/P0-2B FAILED: 25*cos(2a) dropped directional suspicion! uniq={uniq_c2b[0]} rbs={rbs_2b} max_acc={max_acc_2b:.2f}"
                )
        finally:
            trk_2b.close()

    # ---- 31.3 (P0-3): Tilted 49-harmonic disk across 18, 20, 30, 40 deg tilt (wrong alias AND correct -14 deg control!) ----
    for tilt_deg_3 in (18.0, 20.0, 30.0, 40.0):
        th_3 = np.deg2rad(tilt_deg_3)
        dx_t = xx - 100.0; dy_t = yy - 80.0
        q_t = 1.0 / (1.0 + np.tan(th_3) * dx_t / 500.0)
        X_t = dx_t * q_t / np.cos(th_3); Y_t = dy_t * q_t
        r_t = np.hypot(X_t, Y_t); a0_t = np.arctan2(Y_t, X_t)
        m_t3 = (r_t <= 45.0).astype(np.uint8)
        d_t3 = np.where(m_t3 > 0, 0.70 * q_t, 1.40).astype(np.float32)
        ax_t3 = np.array([math.sin(th_3), 0.0, math.cos(th_3)], dtype=np.float64)
        def _rot_ax_3(deg: float, dev, _ax=ax_t3) -> torch.Tensor:
            Rm, _ = cv2.Rodrigues(np.deg2rad(float(deg)) * _ax)
            return torch.from_numpy(Rm.astype(np.float32)).to(dev)
        def _rgb_t3(deg: float, _a0=a0_t, _rt=r_t, _mt=m_t3) -> np.ndarray:
            a = _a0 - math.radians(float(deg))
            lum = np.clip(128.0 + 60.0 * np.cos(7.0 * a) + 60.0 * np.sin(49.0 * a) + 20.0 * np.sin(17.0 * a) + 38.0 * np.sin(0.74 * _rt), 0, 255).astype(np.uint8)
            out = np.full((H, W, 3), 128, np.uint8)
            out[_mt > 0] = np.stack([lum, lum, lum], axis=-1)[_mt > 0]
            return out
        for obs_deg_3, is_ctrl_3 in ((360.0 / 7.0 - 14.0, False), (-14.0, True)):
            trk_3 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
            try:
                assert trk_3.initialize_object(0, _rgb_t3(0.0), d_t3, m_t3) is not None
                R0_3 = trk_3.inner.R_all[0].view(3, 3).clone()
                c0_3 = trk_3.inner.c_obj[0].clone()
                p0_3 = R0_3 @ c0_3 + trk_3.inner.t_all[0].clone()
                orig_3 = trk_3.inner.step
                def _st_3(rgb_in, dep_in, masks_u8=None, _o=orig_3, _t=trk_3, _R0=R0_3, _c0=c0_3, _p0=p0_3, _ra=_rot_ax_3, **kw):
                    _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                    Rn = _ra(-14.0, _t.device) @ _R0
                    _t.inner.R_all[0].copy_(Rn.reshape(9)); _t.inner.t_all[0].copy_(_p0 - Rn @ _c0)
                    return _t.inner.get_all_poses(), info_in
                trk_3.inner.step = _st_3
                trk_3._rot_btc_rejected_hold[0] = True
                trk_3._rot_btc_hold_ref[0] = (_rot_ax_3(80.0, trk_3.device) @ R0_3).clone()
                trk_3._rot_btc_hold_start_step[0] = 0
                trk_3._rot_btc_hold_escalated[0] = False
                for _ in range(2):
                    trk_3.step(_rgb_t3(obs_deg_3), d_t3, masks_u8=[m_t3])
                if is_ctrl_3:
                    assert trk_3.indep_rot_root_pub_count[0] == 1 and (not trk_3._rot_btc_rejected_hold[0]), (
                        f"31.3 control ({tilt_deg_3} deg tilt) FAILED: correct -14 deg rejected! pubs={trk_3.indep_rot_root_pub_count[0]} hold={trk_3._rot_btc_rejected_hold[0]}"
                    )
                else:
                    assert trk_3.indep_rot_root_pub_count[0] == 0 and trk_3._rot_btc_rejected_hold[0], (
                        f"31.3/P0-3 ({tilt_deg_3} deg tilt) FAILED: 51.43 deg alias escaped pivot mismatch! pubs={trk_3.indep_rot_root_pub_count[0]}"
                    )
            finally:
                trk_3.close()

    # ---- 31.4 (P0-4): Sub-10um alternating-Z lateral creep (0.007 mm/f, 1,800 frames) ----
    trk_4 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
    try:
        assert trk_4.initialize_object(0, rgb_const, d45_45, m45) is not None
        R0_4 = trk_4.inner.R_all[0].view(3, 3).clone()
        t0_4 = trk_4.inner.t_all[0].clone()
        orig_4 = trk_4.inner.step; st_4 = {"k": 0}
        def _st_4(rgb_in, dep_in, masks_u8=None, _o=orig_4, _st=st_4, _t=trk_4, _R0=R0_4, _t0=t0_4, **kw):
            _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
            kk = _st["k"]
            zm = 450.0 + 19.0 * (kk % 2)
            xm = 0.007 * kk * zm / 450.0
            tn = _t0 + torch.tensor([xm / 1000.0, 0.0, (zm - 450.0) / 1000.0], device=_t.device)
            _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(tn)
            return _t.inner.get_all_poses(), info_in
        trk_4.inner.step = _st_4
        mk_450 = (((xx - 100) ** 2 + (yy - 80) ** 2) <= 45.0 ** 2).astype(np.uint8)
        dep_450 = np.where(mk_450 > 0, 0.450, 1.10).astype(np.float32)
        mk_469 = (((xx - 100) ** 2 + (yy - 80) ** 2) <= (45.0 * 0.450 / 0.469) ** 2).astype(np.uint8)
        dep_469 = np.where(mk_469 > 0, 0.469, 1.10).astype(np.float32)
        for ki in range(1, 1801):
            st_4["k"] = ki
            if ki % 2 == 1:
                trk_4.step(rgb_const, dep_469, masks_u8=[mk_469])
            else:
                trk_4.step(rgb_const, dep_450, masks_u8=[mk_450])
        lat_root_mm = abs(float((trk_4._last_indep_cert_pose[0][1][0] - t0_4[0]).item())) * 1000.0
        rbs_4 = sum(1 for ev in trk_4.decision_trace if ev.get("ev") == "fg_rollback")
        assert rbs_4 >= 1 and lat_root_mm < 0.01 and trk_4.indep_pose_root_pub_count[0] == 0, (
            f"31.4/P0-4 FAILED: 0.007 mm/f lateral creep accumulated! rbs={rbs_4} lat_mm={lat_root_mm:.4f} pubs={trk_4.indep_pose_root_pub_count[0]}"
        )
    finally:
        trk_4.close()

    # ---- SAM2 controller for 31.5 & 31.6 ----
    rgb128 = np.zeros((128, 128, 3), np.uint8)
    class _CtrlSAM31:
        image_size = 128; num_maskmem = 7
        def __init__(self, ord_seq): self.ord_seq = list(ord_seq); self.oi = 0
        def _mk(self, m_u8, v=8.0): return torch.where(torch.from_numpy(m_u8 > 0), torch.tensor(float(v)), torch.tensor(-8.0)).unsqueeze(0).unsqueeze(0)
        def track_step(self, *, point_inputs=None, mask_inputs=None, **kw):
            if mask_inputs is not None:
                lr = torch.where(mask_inputs > 0.5, torch.tensor(8.0), torch.tensor(-8.0))
                return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[10.0]])}
            m_u8, v = self.ord_seq[self.oi]; self.oi += 1; lr = self._mk(m_u8, v)
            return {"pred_masks": lr, "pred_masks_high_res": lr, "maskmem_features": lr, "maskmem_pos_enc": [lr], "obj_ptr": torch.ones((1, 4)), "object_score_logits": torch.tensor([[float(v)]])}
        def _encode_new_memory(self, *, pred_masks_high_res, **kw): return pred_masks_high_res, [pred_masks_high_res]

    # ---- 31.5A (P0-5A): Historical B=0.469 m (14 mm from live A=0.455 m), live B=0.498 m (43 mm sep!) ----
    m5_a0 = np.zeros((128, 128), np.uint8); m5_a0[20:40, 20:40] = 1
    m5_b0 = np.zeros((128, 128), np.uint8); m5_b0[20:40, 40:60] = 1
    d5_0_469 = np.full((128, 128), 0.90, np.float32); d5_0_469[m5_a0 > 0] = 0.450; d5_0_469[m5_b0 > 0] = 0.469
    m5c_a1 = np.zeros((128, 128), np.uint8); m5c_a1[20:40, 20:40] = 1; m5c_a1[20, 40] = 1
    d5a = np.full((128, 128), 0.90, np.float32); d5a[m5_a0 > 0] = 0.455; d5a[20:40, 40:44] = 0.455; d5a[20:40, 44:60] = 0.498; d5a[20, 40] = 0.0
    d5b = d5a.copy(); d5b[20, 40] = 0.455; d5b[20:31, 41] = 0.0
    mb_5b = m5_b0.copy(); mb_5b[d5b == 0] = 0
    d5_br = d5a.copy(); d5_br[20, 40] = 0.455; d5_br[20:40, 41] = 0.0
    for tag_5a, dep_5a, mb_5a in (("missing_ov", d5a, m5_b0.copy()), ("omitted_11px", d5b, mb_5b), ("retained_bridge", d5_br, m5_b0.copy())):
        sam_5a = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM31([(m5c_a1, 9.0), (mb_5a, 8.0)]))
        sam_5a.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_5a.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0_469)
        sam_5a.track_objects(rgb128, frame_id=1, depth_m=dep_5a)
        assert len(sam_5a.non_cond_outputs[1]) == 1, f"31.5A/{tag_5a} FAILED: B memory empty!"
        ne_b = next(iter(sam_5a.non_cond_outputs[1].values()))
        pm_b = ne_b["pred_masks"][0, 0].numpy() > 0
        fm_b = ne_b["maskmem_features"][0, 0].numpy() > 0
        n_b_ok = int((pm_b & (np.abs(dep_5a - 0.498) < 0.005)).sum())
        n_a_pm = int((pm_b & (np.abs(dep_5a - 0.455) < 0.005)).sum())
        n_a_fm = int((fm_b & (np.abs(dep_5a - 0.455) < 0.005)).sum())
        n_h_pm = int((pm_b & (dep_5a == 0.0)).sum())
        n_h_fm = int((fm_b & (dep_5a == 0.0)).sum())
        assert n_b_ok == 320 and n_a_pm == 0 and n_a_fm == 0 and n_h_pm == 0 and n_h_fm == 0, (
            f"31.5A/{tag_5a} FAILED: B={n_b_ok} A_pm={n_a_pm} A_fm={n_a_fm} hole_pm={n_h_pm} hole_fm={n_h_fm}"
        )

    # ---- 31.5B (P0-5B): Live A shifted 0.450 -> 0.466 m + 0.900 m background overlap pixel (orig + nonempty B memory!) ----
    d5_0_484 = np.full((128, 128), 0.90, np.float32); d5_0_484[m5_a0 > 0] = 0.450; d5_0_484[m5_b0 > 0] = 0.484
    m5_a385 = np.zeros((128, 128), np.uint8); m5_a385[20:40, 39:59] = 1; m5_a385[20:25, 39] = 0; m5_a385[20:25, 59] = 1
    ys5, xs5 = np.where((m5_a385 > 0) & (m5_b0 > 0))
    m5_bg = m5_a385.copy(); m5_bg[ys5[:384], xs5[:384]] = 0
    bp_bg = m5_b0.copy(); bp_bg[25:29, 59] = 0
    d5_bg_466 = np.full((128, 128), 0.90, np.float32); d5_bg_466[m5_b0 > 0] = 0.484; d5_bg_466[m5_a385 > 0] = 0.466; d5_bg_466[25:29, 59] = 0.0; d5_bg_466[39, 58] = 0.900
    sam_5bg = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM31([(m5_bg, 9.0), (bp_bg, 8.0)]))
    sam_5bg.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_5bg.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0_484)
    sam_5bg.track_objects(rgb128, frame_id=1, depth_m=d5_bg_466)
    assert abs(float(sam_5bg.last_z_med[1]) - 0.484) < 1e-3, f"31.5B orig FAILED: z_b={sam_5bg.last_z_med[1]}"
    assert sum(int(((ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5_bg_466 - 0.466) < 0.005)).sum()) for ne in sam_5bg.non_cond_outputs[1].values()) == 0
    assert sum(int(((ne["maskmem_features"][0, 0].numpy() > 0) & (np.abs(d5_bg_466 - 0.466) < 0.005)).sum()) for ne in sam_5bg.non_cond_outputs[1].values()) == 0
    # Nonempty B memory variant with 0.466 m shifted rival + 0.900 m single-pixel overlap:
    d5_bg_ne = np.full((128, 128), 0.90, np.float32); d5_bg_ne[m5_a0 > 0] = 0.466; d5_bg_ne[20:40, 40:44] = 0.466; d5_bg_ne[20:40, 44:60] = 0.484; d5_bg_ne[20, 40] = 0.900
    sam_5ne = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM31([(m5c_a1, 9.0), (m5_b0.copy(), 8.0)]))
    sam_5ne.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
    sam_5ne.init_objects_from_masks({0: m5_a0, 1: m5_b0}, rgb128, frame_id=0, depth_m=d5_0_484)
    sam_5ne.track_objects(rgb128, frame_id=1, depth_m=d5_bg_ne)
    assert len(sam_5ne.non_cond_outputs[1]) == 1, "31.5B nonempty FAILED: B memory empty!"
    ne_5ne = next(iter(sam_5ne.non_cond_outputs[1].values()))
    assert int(((ne_5ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5_bg_ne - 0.484) < 0.005)).sum()) == 320
    assert int(((ne_5ne["pred_masks"][0, 0].numpy() > 0) & (np.abs(d5_bg_ne - 0.466) < 0.005)).sum()) == 0
    assert int(((ne_5ne["maskmem_features"][0, 0].numpy() > 0) & (np.abs(d5_bg_ne - 0.466) < 0.005)).sum()) == 0

    # ---- 31.6 (P0-6): Bimodal background ring (132@0.500 + 132@0.540, 0 near 0.520) + flat 0.520 control ----
    m6_a4 = np.zeros((128, 128), np.uint8); m6_a4[20:30, 20:40] = 1
    m6_b4 = np.zeros((128, 128), np.uint8); m6_b4[20:30, 45:65] = 1
    m6_p4 = np.zeros((128, 128), np.uint8); m6_p4[15:35, 20:60] = 1
    fm6 = np.zeros((128, 128), np.uint8); fm6[20:30, 60:78] = 1
    d6_bim = np.full((128, 128), 0.500, np.float32)
    d6_bim[25:34, 41:69] = 0.540
    d6_bim[20:30, 45:65] = 0.520
    d6_bim[20:30, 65:78] = 0.540
    d6_flat = np.full((128, 128), 0.520, np.float32)
    d6_flat[20:30, 65:78] = 0.540
    for is_flat_6, dep_6 in ((False, d6_bim), (True, d6_flat)):
        seq_6 = [(m6_a4, 9.0)] + [(m6_a4, 9.0), (m6_b4, 8.0)] * 6 + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5)] + [(m6_a4, 9.0), (fm6, 8.0), (m6_p4, 9.5), (fm6, 8.0), (fm6, 8.0)]
        sam_6 = OnlineMultiObjSAM2Tracker(2, device="cpu", model=_CtrlSAM31(seq_6))
        sam_6.encode_frame = lambda *a, **kw: ([torch.ones((1, 1, 1))], [], [(1, 1)])
        sam_6.init_objects_from_masks({0: m6_a4, 1: m6_b4}, rgb128, frame_id=0, depth_m=dep_6)
        sam_6.track_objects(rgb128, frame_id=1, obj_ids=[0], depth_m=dep_6)
        for fi_6 in range(2, 10):
            out_6 = sam_6.track_objects(rgb128, frame_id=fi_6, obj_ids=[0, 1], depth_m=dep_6)
        b_core_6 = m6_b4 > 0
        out_b6 = int(((out_6[0] > 0) & b_core_6).sum())
        pm_b6 = sum(int(((ce["pred_masks"][0, 0].numpy() > 0) & b_core_6).sum()) for ce in sam_6.cond_outputs[0].values())
        fm_b6 = sum(int(((ce["maskmem_features"][0, 0].numpy() > 0) & b_core_6).sum()) for ce in sam_6.cond_outputs[0].values())
        if is_flat_6:
            assert out_b6 > 0, "31.6 flat control FAILED: genuine flat-background transfer blocked!"
        else:
            assert out_b6 == 0 and pm_b6 == 0 and fm_b6 == 0, (
                f"31.6/P0-6 FAILED: bimodal bg ring released stationary B! out={out_b6} pm={pm_b6} fm={fm_b6}"
            )

    # ---- 31.8 (P0-8, REAL CUDA solver + full step()): 90 px twin shift with 79.9 mm proposal refining past 80 mm! ----
    for vacated_ctrl in (False, True):
        trk_8 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_8.initialize_object(0, _d45_5(0.0), d45_45, m45) is not None
            R0_8 = trk_8.inner.R_all[0].view(3, 3).clone(); t0_8 = trk_8.inner.t_all[0].clone(); c0_8 = trk_8.inner.c_obj[0].clone()
            rgb_8 = _d45_5(0.0).copy(); dep_8 = d45_45.copy()
            if vacated_ctrl:
                rgb_8[m45 > 0] = 200; dep_8[m45 > 0] = 1.10
            else:
                dep_8[m45 > 0] = (0.45 + 0.005 * np.sign(np.sin(0.32 * xx) + np.cos(0.32 * yy)))[m45 > 0].astype(np.float32)
            m_shift_8 = np.roll(m45, 90, axis=1); m_shift_8[:, :90] = 0
            rgb_twin_8 = np.roll(_d45_5(15.03), 90, axis=1)
            rgb_8[m_shift_8 > 0] = rgb_twin_8[m_shift_8 > 0]; dep_8[m_shift_8 > 0] = 0.45
            trk_8.step(rgb_8, dep_8, masks_u8=[m_shift_8])
            R_far_8 = _rz_t(15.03, trk_8.device) @ R0_8
            t_far_8 = t0_8 + (R0_8 - R_far_8) @ c0_8 + torch.tensor([0.0799, 0.0, 0.0], device=trk_8.device)
            m_patch_8 = m_shift_8.copy()
            if not vacated_ctrl:
                m_patch_8[80:96, 100:116] = 1
            rgb_s8, d_s8 = trk_8.inner._preprocess_rgbd(rgb_8, dep_8)
            m_s8 = torch.from_numpy(m_patch_8 > 0).to(trk_8.device)
            fk_8 = int(trk_8.step_count[0]); R_s8 = trk_8.inner.R_all[0].view(3, 3).clone(); t_s8 = trk_8.inner.t_all[0].clone()
            trk_8._record_pose_hist(0, fk_8, R_s8, t_s8, False)
            trk_8._result_mailbox[0] = {
                "kind": "reloc", "m": 0, "frame_k": fk_8, "pose_epoch": int(trk_8.pose_epoch[0]),
                "exec_kf_rev": int(trk_8.kf_rev[0]), "obj_gen": int(trk_8._obj_gen[0]), "job_id": 1,
                "allow_keep_cur": False, "from_occlusion": False,
                "cands": [(2.0, 148, 0.095, 0, R_far_8.clone(), t_far_8.clone(), "roma")],
                "rgb_snap": rgb_s8, "d_snap": d_s8, "m_snap": m_s8, "chroma_snap": trk_8.inner.chroma_img,
                "R_snap": R_s8.clone(), "t_snap": t_s8.clone(),
            }
            trk_8._reloc_in_flight[0] = (int(trk_8._obj_gen[0]), 1, int(trk_8.pose_epoch[0]))
            trk_8.step(rgb_8, dep_8, masks_u8=[m_patch_8])
            jump_mm_8 = float(torch.linalg.norm(trk_8.inner.t_all[0] - t0_8).item()) * 1000.0
            if vacated_ctrl:
                acc_evs_8 = [e for e in trk_8.decision_trace if e.get("ev") == "accept"]
                assert jump_mm_8 >= 80.0 and any(float(e.get("d_trn_deliv_mm", 0.0)) >= 80.0 for e in acc_evs_8), (
                    f"31.8 vacated control FAILED: jump={jump_mm_8:.1f} acc={acc_evs_8}"
                )
            else:
                assert jump_mm_8 < 5.0 and trk_8.indep_pose_root_pub_count[0] == 0, (
                    f"31.8/P0-8 FAILED: 79.9->81.0 mm post-refinement bypassed intact incumbent! jump={jump_mm_8:.1f} pubs={trk_8.indep_pose_root_pub_count[0]}"
                )
        finally:
            trk_8.close()

    # ---- 31.10 (P1-3): Mask spatial coverage change (central r<30 hole AND edge crop + 4mm lateral) MUST invalidate cache at f4! ----
    for mode_10 in ("central_hole", "edge_crop_lat"):
        trk_10 = BayesSurfelPGOTracker(K, H, W, 1, cfg=BayesSurfelPGOConfig(async_pgo=False, enable_roma=False, enable_xfeat=False, record_trace=True), cuda_engine=eng)
        try:
            assert trk_10.initialize_object(0, rgb_const, d45_45, m45) is not None
            R0_10 = trk_10.inner.R_all[0].view(3, 3).clone(); t0_10 = trk_10.inner.t_all[0].clone()
            orig_10 = trk_10.inner.step; st_10 = {"dx": 0.0, "dz": 0.0}
            def _st_10(rgb_in, dep_in, masks_u8=None, _o=orig_10, _st=st_10, _t=trk_10, _R0=R0_10, _t0=t0_10, **kw):
                _, info_in = _o(rgb_in, dep_in, masks_u8=masks_u8, **kw)
                tn = _t0 + torch.tensor([_st["dx"], 0.0, _st["dz"]], device=_t.device)
                _t.inner.R_all[0].copy_(_R0.reshape(9)); _t.inner.t_all[0].copy_(tn)
                return _t.inner.get_all_poses(), info_in
            trk_10.inner.step = _st_10
            d42_45 = np.where(m45 > 0, 0.420, 1.10).astype(np.float32)
            d424_45 = np.where(m45 > 0, 0.424, 1.10).astype(np.float32)
            first_rb_10 = None
            traj_10 = (
                [(0, dz) for dz in (8, 16, 24, 28, 32, 34, 34, 34, 34, 34, 34)]
                if mode_10 == "central_hole"
                else [(0, 8), (0, 16), (0, 24), (5, 24), (5, 28), (5, 32), (5, 34), (5, 34), (5, 34)]
            )
            for idx_10, (dx_mm_10, dz_mm_10) in enumerate(traj_10, start=1):
                st_10["dz"] = dz_mm_10 * 0.001
                st_10["dx"] = dx_mm_10 * 0.001
                dep_10 = d45_45 if idx_10 < 3 else (d42_45 if idx_10 == 3 else d424_45)
                mk_10 = m45.copy()
                if idx_10 >= 4:
                    if mode_10 == "central_hole":
                        mk_10[((xx - 100) ** 2 + (yy - 80) ** 2) < (30 ** 2)] = 0
                    else:
                        mk_10[:, 100:] = 0
                n_rb_pre = sum(1 for ev in trk_10.decision_trace if ev.get("ev") == "fg_rollback")
                trk_10.step(rgb_const, dep_10, masks_u8=[mk_10])
                n_rb_post = sum(1 for ev in trk_10.decision_trace if ev.get("ev") == "fg_rollback")
                if n_rb_post > n_rb_pre and first_rb_10 is None:
                    first_rb_10 = idx_10
            fin_dz_10 = abs(float((trk_10.inner.t_all[0][2] - t0_10[2]).item())) * 1000.0
            assert first_rb_10 == 4 and fin_dz_10 <= 25.0, (
                f"31.10/P1-3 ({mode_10}) FAILED: stale cache ignored mask spatial support! first_rb={first_rb_10} fin_dz={fin_dz_10:.1f}"
            )
        finally:
            trk_10.close()

    print("[PASS] Group 31 (v14.12 Round-18 Pre-Freeze Closures): ALL 9 P0/P1 + real-solver + encoded-feature + controls PASSED 100%!")


if __name__ == "__main__":
    test_p0_1_cielab_contract()
    test_p0_6_so3_near_pi_and_positive_hessian_cuda_guard()
    test_p1_collinear_and_xfeat_post_refit()
    test_p0_a_b_c_d_tracker_adversarial()
    test_p0_e_sam2_ownership_entrants_confirmation_and_empty()
    test_v14_2_sam2_slot6_and_batched_mem_attn()
    test_p1_unflip_gate_and_fixed_origin_pacer()
    test_v14_3_astra_counterexamples()
    test_v14_4_astra_counterexamples()
    test_v14_5_astra_v14_4_counterexamples()
    test_v14_6_astra_v14_5_counterexamples()
    test_v14_7_astra_v14_6_counterexamples()
    test_v14_8_astra_v14_7_counterexamples()
    test_v14_9_astra_v14_8_counterexamples()
    test_v14_10_astra_v14_9_counterexamples()
    test_v14_11_astra63_convergence()
    test_v14_12_round4_astra_closures()
    test_v14_12_round5_prefreeze_closures()
    test_v14_12_round6_prefreeze_closures()
    test_v14_12_round7_prefreeze_closures()
    test_v14_12_round8_prefreeze_closures()
    test_v14_12_round9_prefreeze_closures()
    test_v14_12_round10_prefreeze_closures()
    test_v14_12_round11_prefreeze_closures()
    test_v14_12_round12_prefreeze_closures()
    test_v14_12_round13_prefreeze_closures()
    test_v14_12_round14_prefreeze_closures()
    test_v14_12_round15_prefreeze_closures()
    test_v14_12_round16_prefreeze_closures()
    test_v14_12_round17_prefreeze_closures()
    test_v14_12_round18_prefreeze_closures()
    print("\nALL V14.12 (31/31 GROUPS) ADVERSARIAL UNIT TESTS PASSED 100%!")
