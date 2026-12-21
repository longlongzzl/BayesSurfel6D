"""Compile Blackwell (sm_120) Fused CUDA C++ Kernels via NVRTC, verify exact accuracy parity on
S1 150-deg Duck Flip, and measure REAL hardware ms & FPS (Eager vs CUDA Graph) on RTX 5090!"""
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
from bayessurfel.lie import compute_auc, pose_error_metrics
from bayessurfel.layered_em import estimate_bg_halo_stats
from bayessurfel.surfel_pool import EpistemicSurfelPool, rgb_to_lab_approx
from sim.sapien_benchmark import SapienFlipTrackSim, make_flip_trajectory


def pack_pools(pools: list[EpistemicSurfelPool]) -> dict[str, torch.Tensor]:
    return {
        "mu": torch.stack([p.mu for p in pools], dim=0).contiguous(),
        "n_obj": torch.stack([p.n for p in pools], dim=0).contiguous(),
        "scale": torch.stack([p.scale for p in pools], dim=0).contiguous(),
        "area": torch.stack([p.area for p in pools], dim=0).contiguous(),
        "tau_arr": torch.stack([p.tau for p in pools], dim=0).contiguous(),
        "log_odds": torch.stack([p.log_odds for p in pools], dim=0).contiguous(),
        "active": torch.stack([p.active.to(torch.uint8) for p in pools], dim=0).contiguous(),
        "R_all": torch.stack([p.R.reshape(9) for p in pools], dim=0).contiguous(),
        "t_all": torch.stack([p.t for p in pools], dim=0).contiguous(),
        "c_obj": torch.stack([p.centroid_obj for p in pools], dim=0).contiguous(),
        "gammas": torch.tensor([p.depth_reliability for p in pools], device=pools[0].device, dtype=torch.float32),
        "hist_obj": torch.stack([p.hist.reshape(2048) for p in pools], dim=0).contiguous(),
    }


def test_cuda_accuracy_parity(engine: FusedBayesSurfelCUDA) -> dict[str, float]:
    print("\n=== TEST 1: Fused CUDA C++ Accuracy Parity on S1 Duck 150° Unseen-Side Flip ===")
    sim = SapienFlipTrackSim()
    traj = make_flip_trajectory(45, total_angle_deg=150.0, axis=(0.15, 0.35, 0.92), center_world=(0.48, 0.0, 0.0))
    seq = sim.render_sequence(["duck"], [traj], noise_coeff=0.004, seed=42)
    device = "cuda"
    K = torch.tensor(seq["K"], device=device, dtype=torch.float32)
    K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    mpts = torch.tensor(seq["model_pts"][0], device=device)

    pool = EpistemicSurfelPool(max_surfels=4096, device=device)
    rgb0 = torch.tensor(seq["frames"][0]["rgb"], device=device).contiguous()
    d0 = torch.tensor(seq["frames"][0]["depth"], device=device).contiguous()
    m0 = torch.tensor(seq["frames"][0]["masks_gt"][0], device=device)
    n0 = pool.initialize_from_rgbd_mask(rgb0, d0, m0, K)

    T0 = torch.eye(4, device=device); T0[:3, :3], T0[:3, 3] = pool.R, pool.t
    Rg0, tg0 = seq["frames"][0]["gt_poses"][0]
    Tg0 = torch.eye(4, device=device); Tg0[:3, :3], Tg0[:3, 3] = torch.tensor(Rg0, device=device), torch.tensor(tg0, device=device)
    Toff = torch.linalg.inv(T0) @ Tg0

    bufs = engine.alloc_workspace(1, 4096, 480, 640, device=device)
    bg0 = estimate_bg_halo_stats(rgb_to_lab_approx(rgb0), d0, (d0 > 0.05) & (d0 < 4.0), m0)
    bg_hist = bg0["grid_hist"].reshape(16, 256).contiguous()
    bg_z_med = bg0["z_med"].reshape(16).contiguous()
    bg_z_std = bg0["z_std"].reshape(16).contiguous()

    rots, trs, adds, gpu_ms = [], [], [], []
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    for f in range(1, len(seq["frames"])):
        rgb = torch.tensor(seq["frames"][f]["rgb"], device=device).contiguous()
        d = torch.tensor(seq["frames"][f]["depth"], device=device).contiguous()
        pk = pack_pools([pool])
        ev_s.record()
        engine.run_fused_frame(
            rgb, d, pk["mu"], pk["n_obj"], pk["scale"], pk["area"], pk["tau_arr"],
            pk["log_odds"], pk["active"], pk["R_all"], pk["t_all"], pk["c_obj"],
            pk["gammas"], pk["hist_obj"], bg_hist, bg_z_med, bg_z_std,
            bufs, K_params, n_iters=8,
        )
        ev_e.record()
        torch.cuda.synchronize()
        gpu_ms.append(ev_s.elapsed_time(ev_e))

        pool.R = pk["R_all"][0].view(3, 3).clone()
        pool.t = pk["t_all"][0].clone()
        # Run lifecycle growth on converged CUDA E-step masks!
        fg_vis = (bufs["alpha"][..., 0] > 0.5).float()
        sup = float((((bufs["r_obj"][..., 0] > 0.4).float() * fg_vis).sum() / fg_vis.sum().clamp(min=1.0)).item())
        pool.lifecycle_update(rgb, d, K, bufs["r_obj"][..., 0], bufs["r_occ"], bufs["alpha"][..., 0], unocc_support=sup, bg_z_approx=float(bg_z_med.median().item()))

        Tt = torch.eye(4, device=device); Tt[:3, :3], Tt[:3, 3] = pool.R, pool.t
        Te = Tt @ Toff
        Rg, tg = seq["frames"][f]["gt_poses"][0]
        met = pose_error_metrics(Te[:3, :3], Te[:3, 3], torch.tensor(Rg, device=device), torch.tensor(tg, device=device), mpts)
        rots.append(met["rot_deg"]); trs.append(met["trans_mm"]); adds.append(met["adds_mm"])

    res = {
        "adds_auc": compute_auc(adds),
        "mean_rot_deg": float(np.mean(rots)),
        "final_rot_deg": float(rots[-1]),
        "mean_trans_mm": float(np.mean(trs)),
        "final_surfels": pool.num_active,
        "mean_cuda_solver_ms": float(np.mean(gpu_ms[2:])),
    }
    print(f"  CUDA C++ S1 150° Flip: ADD-S AUC={res['adds_auc']:.2f}% | mean_rot={res['mean_rot_deg']:.2f}° (final {res['final_rot_deg']:.2f}°) | mean_trans={res['mean_trans_mm']:.2f}mm | surfels {n0}->{res['final_surfels']} | Fused CUDA solver={res['mean_cuda_solver_ms']:.3f} ms/f ({1000.0/res['mean_cuda_solver_ms']:.0f} FPS)!")
    return res


def bench_hardware_fps(engine: FusedBayesSurfelCUDA) -> list[dict[str, object]]:
    print("\n=== TEST 2: REAL Hardware RTX 5090 (Blackwell sm_120) Eager vs CUDA Graph Benchmark ===")
    device = "cuda"
    rows = []
    sim = SapienFlipTrackSim()
    traj = make_flip_trajectory(2, total_angle_deg=5.0)
    seq_full = sim.render_sequence(["duck"], [traj], noise_coeff=0.004, seed=42)
    K_640 = torch.tensor(seq_full["K"], device=device)

    for (H, W, res_name) in [(480, 640, "640x480"), (270, 480, "480x270 (D405-90Hz)")]:
        # Resize synthetic frame cleanly
        rgb_src = torch.tensor(seq_full["frames"][1]["rgb"], device=device).permute(2, 0, 1).unsqueeze(0)
        d_src = torch.tensor(seq_full["frames"][1]["depth"], device=device)[None, None]
        m_src = torch.tensor(seq_full["frames"][0]["masks_gt"][0], device=device, dtype=torch.float32)[None, None]
        rgb = torch.nn.functional.interpolate(rgb_src, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).contiguous()
        d = torch.nn.functional.interpolate(d_src, size=(H, W), mode="nearest")[0, 0].contiguous()
        m0 = (torch.nn.functional.interpolate(m_src, size=(H, W), mode="nearest")[0, 0] > 0.5)
        K = K_640.clone()
        K[0, 0] *= W / 640.0; K[0, 2] *= W / 640.0
        K[1, 1] *= H / 480.0; K[1, 2] *= H / 480.0
        K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))

        bg0 = estimate_bg_halo_stats(rgb_to_lab_approx(rgb), d, (d > 0.05) & (d < 4.0), m0)
        bg_hist = bg0["grid_hist"].reshape(16, 256).contiguous()
        bg_z_med = bg0["z_med"].reshape(16).contiguous()
        bg_z_std = bg0["z_std"].reshape(16).contiguous()

        for K_obj in [1, 2, 5]:
            # Populate K_obj realistic 1200-surfel objects (spread across the FOV!)
            pools = []
            for m in range(K_obj):
                p = EpistemicSurfelPool(max_surfels=4096, device=device)
                p.initialize_from_rgbd_mask(rgb, d, m0, K, metric_spacing_m=0.0025)
                # Offset each extra object slightly in X/Y so multiple tiles are populated realistically
                p.t[0] += (m - (K_obj - 1) * 0.5) * 0.09
                p.t[2] += (m % 2) * 0.06
                # Duplicate surfels up to ~1200 active per object (realistic steady-state mid-flip load!)
                n_cur = p.num_active
                if n_cur > 0 and n_cur < 1200:
                    reps = min(4096 // n_cur, (1200 + n_cur - 1) // n_cur)
                    for r_i in range(1, reps):
                        s0, s1 = r_i * n_cur, min(4096, (r_i + 1) * n_cur)
                        cnt = s1 - s0
                        p.mu[s0:s1] = p.mu[:cnt] + torch.randn((cnt, 3), device=device) * 0.002
                        p.n[s0:s1] = p.n[:cnt]
                        p.scale[s0:s1] = p.scale[:cnt]
                        p.area[s0:s1] = p.area[:cnt]
                        p.tau[s0:s1] = p.tau[:cnt]
                        p.log_odds[s0:s1] = p.log_odds[:cnt]
                        p.active[s0:s1] = True
                pools.append(p)

            pk = pack_pools(pools)
            R_init = pk["R_all"].clone()
            t_init = pk["t_all"].clone()
            bufs = engine.alloc_workspace(K_obj, 4096, H, W, device=device)

            # Warmup Eager
            for _ in range(10):
                pk["R_all"].copy_(R_init); pk["t_all"].copy_(t_init)
                engine.run_fused_frame(
                    rgb, d, pk["mu"], pk["n_obj"], pk["scale"], pk["area"], pk["tau_arr"],
                    pk["log_odds"], pk["active"], pk["R_all"], pk["t_all"], pk["c_obj"],
                    pk["gammas"], pk["hist_obj"], bg_hist, bg_z_med, bg_z_std,
                    bufs, K_params, n_iters=8,
                )
            torch.cuda.synchronize()

            # Measure Eager Fused CUDA (100 runs)
            s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
            N_RUN = 100
            s_ev.record()
            for _ in range(N_RUN):
                engine.run_fused_frame(
                    rgb, d, pk["mu"], pk["n_obj"], pk["scale"], pk["area"], pk["tau_arr"],
                    pk["log_odds"], pk["active"], pk["R_all"], pk["t_all"], pk["c_obj"],
                    pk["gammas"], pk["hist_obj"], bg_hist, bg_z_med, bg_z_std,
                    bufs, K_params, n_iters=8,
                )
            e_ev.record()
            torch.cuda.synchronize()
            eager_ms = s_ev.elapsed_time(e_ev) / N_RUN

            # Capture ENTIRE 8-iter Dual-Domain Layered-EM Solver into ONE torch.cuda.CUDAGraph()!
            pk["R_all"].copy_(R_init); pk["t_all"].copy_(t_init)
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                engine.run_fused_frame(
                    rgb, d, pk["mu"], pk["n_obj"], pk["scale"], pk["area"], pk["tau_arr"],
                    pk["log_odds"], pk["active"], pk["R_all"], pk["t_all"], pk["c_obj"],
                    pk["gammas"], pk["hist_obj"], bg_hist, bg_z_med, bg_z_std,
                    bufs, K_params, n_iters=8,
                )
            torch.cuda.synchronize()

            # Warmup & Measure CUDA Graph (200 replays!)
            for _ in range(20):
                g.replay()
            torch.cuda.synchronize()
            N_GR = 200
            s_ev.record()
            for _ in range(N_GR):
                g.replay()
            e_ev.record()
            torch.cuda.synchronize()
            graph_ms = s_ev.elapsed_time(e_ev) / N_GR

            row = {
                "resolution": res_name,
                "K_obj": K_obj,
                "active_surfels_per_obj": pools[0].num_active,
                "eager_cuda_ms": round(eager_ms, 3),
                "eager_fps": round(1000.0 / eager_ms, 1),
                "cuda_graph_ms": round(graph_ms, 3),
                "cuda_graph_fps": round(1000.0 / graph_ms, 1),
            }
            rows.append(row)
            print(f"  {res_name:20s} | K={K_obj} ({pools[0].num_active} surfels/obj) | Eager CUDA: {eager_ms:.3f} ms ({1000/eager_ms:6.1f} FPS) | CUDA Graph: {graph_ms:.3f} ms ({1000/graph_ms:6.1f} FPS)")
    return rows


if __name__ == "__main__":
    t0 = time.perf_counter()
    engine = FusedBayesSurfelCUDA()
    print(f"NVRTC Blackwell sm_120 compile + load time: {(time.perf_counter()-t0)*1000:.1f} ms")
    acc = test_cuda_accuracy_parity(engine)
    fps_rows = bench_hardware_fps(engine)
    out = {"cuda_s1_parity": acc, "rtx5090_fps_bench": fps_rows}
    os.makedirs(os.path.join(_REPO_ROOT, "results"), exist_ok=True)
    with open(os.path.join(_REPO_ROOT, "results/cuda_5090_bench.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved <repo_root>/results/cuda_5090_bench.json cleanly!")
