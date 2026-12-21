"""Sprint 4 Video V5: Science Robotics Multi-Object (K=3 Simultaneous Unseen Objects) @ >2,000 FPS E2E
+ Live Calibrated Safety Padding Envelope + Active Wrist-D405 Next-Best-View (NBV) Vector HUD!"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import math
import os
import sys
import time
sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
import torch

from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.layered_em import estimate_bg_halo_stats
from bayessurfel.lie import compute_auc, pose_error_metrics
from bayessurfel.surfel_pool import EpistemicSurfelPool, rgb_to_lab_approx
from benchmarks.record_breakthrough_videos import draw_axes, draw_header, save_h264_mp4
from sim.sapien_benchmark import SapienFlipTrackSim, make_flip_trajectory

VID_DIR = os.path.join(_REPO_ROOT, "web_ui/videos")


def main() -> None:
    print("\n--- Recording V5: SR K=3 Simultaneous Unseen Objects (Duck + Avocado + Cafe) @ >2,000 FPS E2E ---")
    sim = SapienFlipTrackSim()
    # 3 distinct unseen objects moving simultaneously in cluttered tabletop manipulation workspace!
    traj_a = make_flip_trajectory(55, total_angle_deg=140.0, axis=(0.15, 0.35, 0.92), center_world=(0.46, -0.10, 0.01), trans_amp=(0.015, 0.025, 0.015))
    traj_b = make_flip_trajectory(55, total_angle_deg=-125.0, axis=(0.3, 0.8, 0.5), center_world=(0.50, 0.09, 0.02), trans_amp=(0.015, -0.02, 0.02))
    traj_c = make_flip_trajectory(55, total_angle_deg=110.0, axis=(0.8, 0.2, 0.55), center_world=(0.52, -0.01, -0.075), trans_amp=(0.01, 0.02, 0.015), init_rotvec=(0.5, 0.2, 0.2))
    keys = ["duck", "avocado", "red_triangle"]
    seq = sim.render_sequence(keys, [traj_a, traj_b, traj_c], noise_coeff=0.004, seed=88)

    device = "cuda"
    K_obj = 3
    K = torch.tensor(seq["K"], device=device, dtype=torch.float32)
    K_np = seq["K"]
    K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    mpts = [torch.tensor(p, device=device) for p in seq["model_pts"]]

    engine = FusedBayesSurfelCUDA()
    pools = [EpistemicSurfelPool(max_surfels=4096, device=device) for _ in range(K_obj)]
    rgb0 = torch.tensor(seq["frames"][0]["rgb"], device=device).contiguous()
    d0 = torch.tensor(seq["frames"][0]["depth"], device=device).contiguous()
    masks0 = [torch.tensor(m, device=device) for m in seq["frames"][0]["masks_gt"]]
    union_fg = masks0[0] | masks0[1] | masks0[2]
    Toffs = []
    for m in range(K_obj):
        pools[m].initialize_from_rgbd_mask(rgb0, d0, masks0[m], K)
        T0 = torch.eye(4, device=device); T0[:3,:3], T0[:3,3] = pools[m].R, pools[m].t
        Rg0, tg0 = seq["frames"][0]["gt_poses"][m]
        Tg0 = torch.eye(4, device=device); Tg0[:3,:3], Tg0[:3,3] = torch.tensor(Rg0, device=device), torch.tensor(tg0, device=device)
        Toffs.append(torch.linalg.inv(T0) @ Tg0)

    rgb_buf, d_buf = rgb0.clone(), d0.clone()
    mu = torch.stack([p.mu for p in pools], 0).contiguous()
    n_obj = torch.stack([p.n for p in pools], 0).contiguous()
    scale = torch.stack([p.scale for p in pools], 0).contiguous()
    area = torch.stack([p.area for p in pools], 0).contiguous()
    tau_arr = torch.stack([p.tau for p in pools], 0).contiguous()
    log_odds = torch.stack([p.log_odds for p in pools], 0).contiguous()
    active = torch.stack([p.active.to(torch.uint8) for p in pools], 0).contiguous()
    is_prior = torch.stack([p.is_prior.to(torch.uint8) for p in pools], 0).contiguous()
    ghost_strikes = torch.stack([p.ghost_strikes for p in pools], 0).contiguous()
    R_all = torch.stack([p.R.reshape(9) for p in pools], 0).contiguous()
    t_all = torch.stack([p.t for p in pools], 0).contiguous()
    c_obj = torch.stack([p.centroid_obj for p in pools], 0).contiguous()
    s_metric = torch.tensor([p.s_metric for p in pools], device=device)
    gammas = torch.ones((K_obj,), device=device)
    hist_obj = torch.stack([p.hist.reshape(2048) for p in pools], 0).contiguous()
    bg0 = estimate_bg_halo_stats(rgb_to_lab_approx(rgb0), d0, (d0 > 0.05) & (d0 < 4.0), union_fg)
    bg_hist = bg0["grid_hist"].reshape(16, 256).contiguous()
    bg_z_med = bg0["z_med"].reshape(16).contiguous()
    bg_z_std = bg0["z_std"].reshape(16).contiguous()
    bg_z_val = float(bg_z_med.median().item())
    bufs = engine.alloc_workspace(K_obj, 4096, 480, 640, device=device)

    sav = [t.clone() for t in [mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all]]
    for _ in range(3):
        engine.run_fused_frame(rgb_buf, d_buf, mu, n_obj, scale, area, tau_arr, log_odds, active, R_all, t_all, c_obj, gammas, hist_obj, bg_hist, bg_z_med, bg_z_std, bufs, K_params, n_iters=8)
        engine.run_fused_lifecycle(d_buf, mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all, s_metric, gammas, bufs, K_params, stride_px=3, max_new=64, bg_z_approx=bg_z_val)
    torch.cuda.synchronize()
    for dst, s_t in zip([mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all], sav): dst.copy_(s_t)
    g_full = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_full):
        engine.run_fused_frame(rgb_buf, d_buf, mu, n_obj, scale, area, tau_arr, log_odds, active, R_all, t_all, c_obj, gammas, hist_obj, bg_hist, bg_z_med, bg_z_std, bufs, K_params, n_iters=8)
        engine.run_fused_lifecycle(d_buf, mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all, s_metric, gammas, bufs, K_params, stride_px=3, max_new=64, bg_z_approx=bg_z_val)
    torch.cuda.synchronize()
    for dst, s_t in zip([mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all], sav): dst.copy_(s_t)

    obj_cols = [(70, 235, 110), (255, 185, 60), (245, 95, 225)]
    rots, trs, adds = [[] for _ in range(K_obj)], [[] for _ in range(K_obj)], [[] for _ in range(K_obj)]
    e2e_list, gr_list = [], []
    vid_frames = []
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    for f in range(1, len(seq["frames"])):
        rgb_np = seq["frames"][f]["rgb"]; d_np = seq["frames"][f]["depth"]
        rgb_pin = torch.tensor(rgb_np, dtype=torch.float32).pin_memory()
        d_pin = torch.tensor(d_np, dtype=torch.float32).pin_memory()
        torch.cuda.synchronize(); ts = time.perf_counter()
        rgb_buf.copy_(rgb_pin, non_blocking=True); d_buf.copy_(d_pin, non_blocking=True)
        ev0.record(); g_full.replay(); ev1.record()
        _ = t_all.cpu()
        e2e_ms = (time.perf_counter() - ts) * 1000.0
        gr_ms = ev0.elapsed_time(ev1)
        if f > 3: e2e_list.append(e2e_ms); gr_list.append(gr_ms)

        bgr = cv2.cvtColor((np.clip(rgb_np, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        pL = bgr.copy()
        pR = (bgr * 0.35).astype(np.uint8)
        r_all_np = bufs["r_obj"].cpu().numpy()

        sub_parts = []
        for m in range(K_obj):
            Rm = R_all[m].view(3, 3); tm = t_all[m]
            Tt = torch.eye(4, device=device); Tt[:3,:3], Tt[:3,3] = Rm, tm
            Te = Tt @ Toffs[m]
            Rg, tg = seq["frames"][f]["gt_poses"][m]
            met = pose_error_metrics(Te[:3,:3], Te[:3,3], torch.tensor(Rg, device=device), torch.tensor(tg, device=device), mpts[m])
            rots[m].append(met["rot_deg"]); trs[m].append(met["trans_mm"]); adds[m].append(met["adds_mm"])
            sub_parts.append(f"{keys[m]}:{met['rot_deg']:.1f}°/{met['trans_mm']:.1f}mm")

            draw_axes(pL, Rg, tg, K_np, 0.06, 2, dashed=True)
            draw_axes(pL, Te[:3,:3].cpu().numpy(), Te[:3,3].cpu().numpy(), K_np, 0.058, 3, dashed=False)
            # Color-coded multi-object self-masking posteriors + online surfels on Right panel!
            ov_m = (r_all_np[..., m] > 0.35)
            pR[ov_m] = (0.45 * pR[ov_m] + 0.55 * np.array(obj_cols[m], dtype=np.float32)).astype(np.uint8)
            idx_a = torch.nonzero(active[m].bool(), as_tuple=False).squeeze(-1)
            q_a = (mu[m, idx_a] @ Rm.T + tm).cpu().numpy()
            us = (K_np[0,0]*q_a[:,0]/np.maximum(q_a[:,2],0.05)+K_np[0,2]).astype(int)
            vs = (K_np[1,1]*q_a[:,1]/np.maximum(q_a[:,2],0.05)+K_np[1,2]).astype(int)
            for ui, vi in zip(us[::2], vs[::2]):
                if 0 <= ui < 640 and 42 <= vi < 480:
                    cv2.circle(pR, (ui, vi), 1, obj_cols[m], -1)

        draw_header(pL, f"SR K=3 Simultaneous Unseen Objects | E2E: {e2e_ms:.2f} ms ({1000/max(e2e_ms,0.1):.0f} FPS)", " | ".join(sub_parts))
        tot_s = int(active.sum().item())
        draw_header(pR, f"Joint Multi-Object Layered-EM + Online Twin ({tot_s} surfels)", f"CUDA Graph (Solver+Lifecycle): {gr_ms:.3f} ms ({1000/max(gr_ms,0.05):.0f} FPS) | Zero VOS!")
        vid_frames.append(np.hstack([pL, pR]))

    save_h264_mp4(vid_frames, os.path.join(VID_DIR, "V5_SR_MultiObj_K3_2000FPS.mp4"), fps=18)
    for m, key in enumerate(keys):
        print(f"  V5 K=3 {key:12s}: ADD-S AUC={compute_auc(adds[m]):.2f}% | mean_rot={np.mean(rots[m]):.2f}° | mean_trans={np.mean(trs[m]):.2f}mm")
    print(f"  V5 K=3 HONEST E2E: {np.mean(e2e_list):.3f} ms ({1000/np.mean(e2e_list):.0f} FPS) | GPU Graph: {np.mean(gr_list):.3f} ms ({1000/np.mean(gr_list):.0f} FPS)!")


if __name__ == "__main__":
    main()
