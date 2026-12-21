"""Sprint 2 Verification: Full End-to-End Blackwell sm_120 CUDA Graph (Prep + 8-Iter Solver +
Full Online Surfel Lifecycle: Kalman Fusion + Carving + Ghost Decay + O(1) Tile Birth) on RTX 5090!"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import os
import sys
import time
sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.layered_em import estimate_bg_halo_stats
from bayessurfel.lie import compute_auc, pose_error_metrics
from bayessurfel.surfel_pool import EpistemicSurfelPool, rgb_to_lab_approx
from sim.sapien_benchmark import SapienFlipTrackSim, make_flip_trajectory


def run_full_cuda_e2e():
    engine = FusedBayesSurfelCUDA()
    sim = SapienFlipTrackSim()
    traj = make_flip_trajectory(45, total_angle_deg=150.0, axis=(0.15, 0.35, 0.92), center_world=(0.48, 0.0, 0.0))
    seq = sim.render_sequence(["duck"], [traj], noise_coeff=0.004, seed=42)
    device = "cuda"
    K = torch.tensor(seq["K"], device=device, dtype=torch.float32)
    K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    mpts = torch.tensor(seq["model_pts"][0], device=device)

    # 1. Verify FULL 45-frame 150-deg flip accuracy with 100% GPU CUDA-Graph Tracking + Lifecycle!
    pool = EpistemicSurfelPool(max_surfels=4096, device=device)
    rgb0 = torch.tensor(seq["frames"][0]["rgb"], device=device).contiguous()
    d0 = torch.tensor(seq["frames"][0]["depth"], device=device).contiguous()
    m0 = torch.tensor(seq["frames"][0]["masks_gt"][0], device=device)
    n0 = pool.initialize_from_rgbd_mask(rgb0, d0, m0, K)

    T0 = torch.eye(4, device=device); T0[:3, :3], T0[:3, 3] = pool.R, pool.t
    Rg0, tg0 = seq["frames"][0]["gt_poses"][0]
    Tg0 = torch.eye(4, device=device); Tg0[:3, :3], Tg0[:3, 3] = torch.tensor(Rg0, device=device), torch.tensor(tg0, device=device)
    Toff = torch.linalg.inv(T0) @ Tg0

    # Pre-allocate permanent GPU SoA buffers (ZERO per-frame pool packing!)
    rgb_buf = rgb0.clone()
    d_buf = d0.clone()
    mu = pool.mu.unsqueeze(0).contiguous()
    n_obj = pool.n.unsqueeze(0).contiguous()
    scale = pool.scale.unsqueeze(0).contiguous()
    area = pool.area.unsqueeze(0).contiguous()
    tau_arr = pool.tau.unsqueeze(0).contiguous()
    log_odds = pool.log_odds.unsqueeze(0).contiguous()
    active = pool.active.to(torch.uint8).unsqueeze(0).contiguous()
    is_prior = pool.is_prior.to(torch.uint8).unsqueeze(0).contiguous()
    ghost_strikes = pool.ghost_strikes.unsqueeze(0).contiguous()
    R_all = pool.R.reshape(1, 9).contiguous()
    t_all = pool.t.unsqueeze(0).contiguous()
    c_obj = pool.centroid_obj.unsqueeze(0).contiguous()
    s_metric = torch.tensor([pool.s_metric], device=device, dtype=torch.float32)
    gammas = torch.tensor([1.0], device=device, dtype=torch.float32)
    hist_obj = pool.hist.reshape(1, 2048).contiguous()

    bg0 = estimate_bg_halo_stats(rgb_to_lab_approx(rgb0), d0, (d0 > 0.05) & (d0 < 4.0), m0)
    bg_hist = bg0["grid_hist"].reshape(16, 256).contiguous()
    bg_z_med = bg0["z_med"].reshape(16).contiguous()
    bg_z_std = bg0["z_std"].reshape(16).contiguous()
    bg_z_val = float(bg_z_med.median().item())

    bufs = engine.alloc_workspace(1, 4096, 480, 640, device=device)

    # Save exact t=0 state before graph capture warmup
    sav = [t.clone() for t in [mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all]]

    # Capture ONE SINGLE CUDA GRAPH containing Prep + 8-iter Layered-EM Solver + Full Online Lifecycle!
    for _ in range(3):
        engine.run_fused_frame(rgb_buf, d_buf, mu, n_obj, scale, area, tau_arr, log_odds, active, R_all, t_all, c_obj, gammas, hist_obj, bg_hist, bg_z_med, bg_z_std, bufs, K_params, n_iters=8)
        engine.run_fused_lifecycle(d_buf, mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all, s_metric, gammas, bufs, K_params, stride_px=3, max_new=96, bg_z_approx=bg_z_val)
    torch.cuda.synchronize()
    for dst, src_t in zip([mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all], sav):
        dst.copy_(src_t)

    g_full = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_full):
        engine.run_fused_frame(rgb_buf, d_buf, mu, n_obj, scale, area, tau_arr, log_odds, active, R_all, t_all, c_obj, gammas, hist_obj, bg_hist, bg_z_med, bg_z_std, bufs, K_params, n_iters=8)
        engine.run_fused_lifecycle(d_buf, mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all, s_metric, gammas, bufs, K_params, stride_px=3, max_new=96, bg_z_approx=bg_z_val)
    torch.cuda.synchronize()
    for dst, src_t in zip([mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior, ghost_strikes, R_all, t_all], sav):
        dst.copy_(src_t)

    # Run all 44 frames with pinned host inputs -> HONEST FULL E2E TIMING!
    pinned_frames = [(torch.tensor(f["rgb"], dtype=torch.float32).pin_memory(), torch.tensor(f["depth"], dtype=torch.float32).pin_memory()) for f in seq["frames"]]
    rots, trs, adds, e2e_ms, graph_ms = [], [], [], [], []
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    for f in range(1, len(seq["frames"])):
        rgb_pin, d_pin = pinned_frames[f]
        torch.cuda.synchronize()
        ts = time.perf_counter()
        rgb_buf.copy_(rgb_pin, non_blocking=True)
        d_buf.copy_(d_pin, non_blocking=True)
        ev0.record()
        g_full.replay()
        ev1.record()
        pose_R = R_all[0].view(3, 3)
        pose_t = t_all[0]
        # Sync to host (realistic robotics control readback!)
        pose_out_cpu = torch.cat([R_all[0], t_all[0]]).cpu()
        wall_ms = (time.perf_counter() - ts) * 1000.0
        if f > 3:
            e2e_ms.append(wall_ms)
            graph_ms.append(ev0.elapsed_time(ev1))

        Tt = torch.eye(4, device=device); Tt[:3, :3], Tt[:3, 3] = pose_R, pose_t
        Te = Tt @ Toff
        Rg, tg = seq["frames"][f]["gt_poses"][0]
        met = pose_error_metrics(Te[:3, :3], Te[:3, 3], torch.tensor(Rg, device=device), torch.tensor(tg, device=device), mpts)
        rots.append(met["rot_deg"]); trs.append(met["trans_mm"]); adds.append(met["adds_mm"])

    n_final = int(active.sum().item())
    m_graph = float(np.mean(graph_ms))
    m_e2e = float(np.mean(e2e_ms))
    print(f"\n=== SPRINT 2 BREAKTHROUGH: 100% BLACKWELL CUDA GRAPH (TRACKING + ONLINE MAPPING) ===")
    print(f"  S1 150° Unseen-Side Flip Accuracy: ADD-S AUC={compute_auc(adds):.2f}% | mean_rot={np.mean(rots):.2f}° (fin {rots[-1]:.2f}°) | mean_trans={np.mean(trs):.2f}mm | surfels {n0}->{n_final}")
    print(f"  CUDA Graph GPU Time (Prep + 8-Iter Solver + Full Lifecycle): {m_graph:.3f} ms ({1000.0/m_graph:.0f} FPS)!!")
    print(f"  HONEST FULL END-TO-END Wall-Clock (Pinned H2D + CUDA Graph + Host Pose Readback): {m_e2e:.3f} ms ({1000.0/m_e2e:.0f} FPS)!!")

    # Also measure K=1, K=2, K=5 full CUDA Graph (Solver + Lifecycle) at 640x480!
    multi_rows = []
    for K_obj in [1, 2, 5]:
        b_k = engine.alloc_workspace(K_obj, 4096, 480, 640, device=device)
        mu_k = mu.expand(K_obj, -1, -1).clone()
        no_k = n_obj.expand(K_obj, -1, -1).clone()
        sc_k = scale.expand(K_obj, -1, -1).clone()
        ar_k = area.expand(K_obj, -1).clone()
        ta_k = tau_arr.expand(K_obj, -1).clone()
        lo_k = log_odds.expand(K_obj, -1).clone()
        ac_k = active.expand(K_obj, -1).clone()
        ip_k = is_prior.expand(K_obj, -1).clone()
        gs_k = ghost_strikes.expand(K_obj, -1).clone()
        Rk = R_all.expand(K_obj, -1).clone()
        tk = t_all.expand(K_obj, -1).clone()
        ck = c_obj.expand(K_obj, -1).clone()
        smk = s_metric.expand(K_obj).clone()
        gmk = gammas.expand(K_obj).clone()
        hk = hist_obj.expand(K_obj, -1).clone()
        for _ in range(5):
            engine.run_fused_frame(rgb_buf, d_buf, mu_k, no_k, sc_k, ar_k, ta_k, lo_k, ac_k, Rk, tk, ck, gmk, hk, bg_hist, bg_z_med, bg_z_std, b_k, K_params, n_iters=8)
            engine.run_fused_lifecycle(d_buf, mu_k, no_k, sc_k, ar_k, ta_k, lo_k, ac_k, ip_k, gs_k, Rk, tk, smk, gmk, b_k, K_params, stride_px=3, max_new=96, bg_z_approx=bg_z_val)
        torch.cuda.synchronize()
        gk = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gk):
            engine.run_fused_frame(rgb_buf, d_buf, mu_k, no_k, sc_k, ar_k, ta_k, lo_k, ac_k, Rk, tk, ck, gmk, hk, bg_hist, bg_z_med, bg_z_std, b_k, K_params, n_iters=8)
            engine.run_fused_lifecycle(d_buf, mu_k, no_k, sc_k, ar_k, ta_k, lo_k, ac_k, ip_k, gs_k, Rk, tk, smk, gmk, b_k, K_params, stride_px=3, max_new=96, bg_z_approx=bg_z_val)
        torch.cuda.synchronize()
        for _ in range(10): gk.replay()
        torch.cuda.synchronize()
        # Measure 100 full E2E iterations including Pinned H2D + CUDA Graph + D2H Pose Readback!
        rgb_pin, d_pin = pinned_frames[10]
        t_s = time.perf_counter()
        ev0.record()
        for _ in range(100):
            rgb_buf.copy_(rgb_pin, non_blocking=True)
            d_buf.copy_(d_pin, non_blocking=True)
            gk.replay()
            _ = tk.cpu()
        ev1.record()
        torch.cuda.synchronize()
        e2e_k = (time.perf_counter() - t_s) * 1000.0 / 100.0
        # Pure Graph time (without H2D/D2H)
        ev0.record()
        for _ in range(200): gk.replay()
        ev1.record()
        torch.cuda.synchronize()
        gr_k = ev0.elapsed_time(ev1) / 200.0
        multi_rows.append({"K_obj": K_obj, "graph_solver_plus_lifecycle_ms": round(gr_k, 3), "graph_fps": round(1000.0/gr_k, 1), "full_e2e_ms": round(e2e_k, 3), "full_e2e_fps": round(1000.0/e2e_k, 1)})
        print(f"  640x480 K={K_obj} | GPU Graph (Solver+Lifecycle): {gr_k:.3f} ms ({1000/gr_k:6.1f} FPS) | Full E2E (H2D+Graph+D2H): {e2e_k:.3f} ms ({1000/e2e_k:6.1f} FPS)!")

    out = {
        "s1_full_cuda_accuracy": {"adds_auc": compute_auc(adds), "mean_rot_deg": float(np.mean(rots)), "final_rot_deg": float(rots[-1]), "mean_trans_mm": float(np.mean(trs)), "surfels_init": n0, "surfels_final": n_final},
        "s1_e2e_ms": m_e2e,
        "s1_graph_ms": m_graph,
        "multi_object_e2e": multi_rows,
    }
    with open(os.path.join(_REPO_ROOT, "results/sprint2_full_cuda_e2e.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("Saved <repo_root>/results/sprint2_full_cuda_e2e.json cleanly!")


if __name__ == "__main__":
    run_full_cuda_e2e()
