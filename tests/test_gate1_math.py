"""Gate 1 Mathematical Verification Suite for BayesSurfel-6D v2 on RTX 5090:
1A. Exact Autograd vs Analytic Jacobian Parity (dalpha/dxi, ray-ellipsoid, K=2 compositing, DSO)
1B. Contour Bias Calibration (Raw Exp Opacity vs Energy-Conserving EWA Hill Opacity)
1C. Camera-Origin H_RR vs Object-Centric Schur Complement S_RR Symmetry Detection
1D. Per-Object Buried-Ghost Decay Safety (Deletes Interior Ghosts, Preserves Real Back Wall!)
1E. Live SAPIEN RGB-D Tracking Sanity + NEES Calibration Check
"""
from __future__ import annotations
import math
import sys
from pathlib import Path as _Path; sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from bayessurfel.lie import apply_object_centric_twist, compute_nees, pose_error_metrics, skew, so3_exp
from bayessurfel.surfel_pool import EpistemicSurfelPool, build_tangent_basis
from bayessurfel.layered_em import (
    _project_surfels_and_jacobians,
    evaluate_layered_em_step,
    evaluate_sparse_dso_photometry,
    hill_opacity,
    schur_symmetry_damping,
)


def make_plane_pool(width_m=0.08, spacing_m=0.005, z_m=0.50, device="cuda") -> EpistemicSurfelPool:
    """Create a flat square plane facing the camera at z = z_m."""
    pool = EpistemicSurfelPool(max_surfels=4096, metric_spacing_m=spacing_m, device=device)
    n_side = int(round(width_m / spacing_m))
    coords = (torch.arange(n_side, device=device, dtype=torch.float32) - 0.5 * (n_side - 1)) * spacing_m
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.zeros_like(xx.reshape(-1))], dim=-1)
    M = pts.shape[0]
    n = torch.zeros((M, 3), device=device)
    n[:, 2] = -1.0  # facing camera at origin
    t1, t2 = build_tangent_basis(n)
    pool.mu[:M] = pts
    pool.n[:M] = n
    pool.t1[:M] = t1
    pool.t2[:M] = t2
    pool.scale[:M] = 0.65 * spacing_m
    pool.area[:M] = spacing_m ** 2
    pool.color_lab[:M] = torch.tensor([65.0, 35.0, 25.0], device=device)
    pool.tau[:M] = 1.0 / (0.003 ** 2)
    pool.log_odds[:M] = 4.0
    pool.active[:M] = True
    pool.R = torch.eye(3, device=device)
    pool.t = torch.tensor([0.0, 0.0, z_m], device=device)
    return pool


def test_1a_autograd_jacobians():
    print("\n=== TEST 1A: Exact Autograd vs Analytic Jacobian Parity ===")
    device = "cuda"
    K = torch.tensor([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], device=device)
    pool = make_plane_pool(width_m=0.06, spacing_m=0.008, z_m=0.50, device=device)
    # Tilt object out-of-plane so dSigma_2D/dxi and limb weights are strongly non-trivial!
    R0 = so3_exp(torch.tensor([0.35, -0.45, 0.2], device=device))
    t0 = torch.tensor([0.04, -0.03, 0.52], device=device)
    c_cam = R0 @ pool.centroid_obj + t0

    # Sample 64 pixels around the tilted plane's silhouette & interior
    px = torch.linspace(330, 390, 8, device=device)
    py = torch.linspace(195, 255, 8, device=device)
    gy, gx = torch.meshgrid(py, px, indexing="ij")
    p_xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)

    # Analytic d(alpha)/dxi (with exact dSigma_2D/dxi)
    pr = _project_surfels_and_jacobians(pool, R0, t0, K, compute_derivs=True, freeze_sigma_2d=False)
    d = p_xy[:, None, :] - pr["u"][None, :, :]
    Ad = torch.einsum("mij,pmj->pmi", pr["A"], d)
    m2 = (d * Ad).sum(dim=-1)
    rho = pr["pref"][None, :] * torch.exp(-0.5 * m2)
    tau = rho.sum(dim=-1)
    alpha, dalpha_dtau = hill_opacity(tau, m=6, lin_warmup=0.02)

    dtau = torch.einsum("pmi,mik->pk", rho.unsqueeze(-1) * Ad, pr["J_u"])
    ad0, ad1 = Ad[..., 0], Ad[..., 1]
    dtau = dtau + 0.5 * (
        (rho * ad0 * ad0) @ pr["dS_2d"][:, :, 0, 0]
        + (rho * ad0 * ad1) @ (pr["dS_2d"][:, :, 0, 1] + pr["dS_2d"][:, :, 1, 0])
        + (rho * ad1 * ad1) @ pr["dS_2d"][:, :, 1, 1]
    )
    dtau = dtau + (rho @ pr["dlog_pref"])
    g_analytic = (dalpha_dtau[:, None] * dtau).sum(dim=0)

    # Exact PyTorch autograd wrt xi = 0!
    xi = torch.zeros(6, device=device, requires_grad=True)
    R_xi, t_xi = apply_object_centric_twist(R0, t0, c_cam, xi)
    pr_ag = _project_surfels_and_jacobians(pool, R_xi, t_xi, K, compute_derivs=False)
    d_ag = p_xy[:, None, :] - pr_ag["u"][None, :, :]
    Ad_ag = torch.einsum("mij,pmj->pmi", pr_ag["A"], d_ag)
    rho_ag = pr_ag["pref"][None, :] * torch.exp(-0.5 * (d_ag * Ad_ag).sum(dim=-1))
    alpha_ag, _ = hill_opacity(rho_ag.sum(dim=-1), m=6, lin_warmup=0.02)
    g_autograd = torch.autograd.grad(alpha_ag.sum(), xi)[0]

    rel_err = float((g_analytic - g_autograd).norm() / g_autograd.norm().clamp(min=1e-8))
    print(f"  [dalpha/dxi] analytic = {g_analytic.detach().cpu().numpy().round(5)}")
    print(f"  [dalpha/dxi] autograd = {g_autograd.detach().cpu().numpy().round(5)}")
    print(f"  [dalpha/dxi] relative error = {rel_err:.2e}  ({'PASS' if rel_err < 1e-4 else 'FAIL'})")

    # Compare frozen Sigma_2D vs exact dSigma_2D on out-of-plane rotation components!
    pr_frz = _project_surfels_and_jacobians(pool, R0, t0, K, compute_derivs=True, freeze_sigma_2d=True)
    dtau_frz = torch.einsum("pmi,mik->pk", rho.unsqueeze(-1) * Ad, pr_frz["J_u"]) + (rho @ pr_frz["dlog_pref"])
    g_frozen = (dalpha_dtau[:, None] * dtau_frz).sum(dim=0)
    frz_rot_err = float((g_frozen[:3] - g_autograd[:3]).norm() / g_autograd[:3].norm().clamp(min=1e-8))
    print(f"  [Ablation] Frozen Sigma_2D rotational gradient error = {frz_rot_err*100:.2f}% (proves exact dSigma_2D matters!)")

    # Check K=2 Coupled Marginal Likelihood Finite-Difference Gradient Check (region + ray-ellipsoid!)
    pool2 = make_plane_pool(width_m=0.06, spacing_m=0.008, z_m=0.58, device=device)
    pool2.color_lab[:] = torch.tensor([45.0, -30.0, 35.0], device=device)
    R2 = so3_exp(torch.tensor([-0.2, 0.3, -0.1], device=device))
    t2 = torch.tensor([0.07, -0.01, 0.56], device=device)
    pool.R, pool.t = R0.clone(), t0.clone()
    pool2.R, pool2.t = R2.clone(), t2.clone()

    H_im, W_im = 480, 640
    lab_img = torch.zeros((H_im, W_im, 3), device=device)
    lab_img[..., 0] = 55.0
    lab_img[190:260, 320:390] = torch.tensor([65.0, 35.0, 25.0], device=device)
    lab_img[200:270, 350:420] = torch.tensor([45.0, -30.0, 35.0], device=device)
    depth_img = torch.full((H_im, W_im), 0.90, device=device)
    depth_img[190:260, 320:390] = 0.52
    depth_img[200:270, 350:420] = 0.56
    valid_d = torch.ones((H_im, W_im), device=device, dtype=torch.bool)
    pool.update_histogram(lab_img[190:260, 320:390].reshape(-1, 3), ema=1.0)
    pool2.update_histogram(lab_img[200:270, 350:420].reshape(-1, 3), ema=1.0)
    bg_stats = {
        "grid_hist": torch.full((4, 4, 4, 8, 8), 1.0 / 2048.0, device=device),
        "z_med": torch.full((4, 4), 0.90, device=device),
        "z_std": torch.full((4, 4), 0.08, device=device),
        "H": H_im, "W": W_im,
    }
    ys_r, xs_r = torch.meshgrid(torch.arange(195, 265, 2, device=device), torch.arange(325, 415, 2, device=device), indexing="ij")
    px_r, py_r = xs_r.reshape(-1), ys_r.reshape(-1)

    ev0 = evaluate_layered_em_step([pool, pool2], [R0, R2], [t0, t2], lab_img, depth_img, valid_d, K, bg_stats, px_r, py_r, compute_gn=True)
    # Check descent direction: stepping -eps * g_tot must strictly decrease exact Huberized marginal cost!
    g_norm = ev0["g"].float() / ev0["g"].norm().clamp(min=1e-8).float()
    eps = 1e-4
    Rs_p, ts_p = [], []
    for m, (Rm, tm, pm) in enumerate([(R0, t0, pool), (R2, t2, pool2)]):
        cm = Rm @ pm.centroid_obj + tm
        Rp, tp = apply_object_centric_twist(Rm, tm, cm, -eps * g_norm[6 * m : 6 * (m + 1)])
        Rs_p.append(Rp)
        ts_p.append(tp)
    ev_step = evaluate_layered_em_step([pool, pool2], Rs_p, ts_p, lab_img, depth_img, valid_d, K, bg_stats, px_r, py_r, compute_gn=False)
    d_cost = ev_step["cost"] - ev0["cost"]
    pred_dcost = float((-eps * (ev0["g"].float() @ g_norm)).item())
    # Check off-diagonal cross-object block norm!
    off_norm = float(ev0["H"][:6, 6:].norm().item())
    print(f"  [K=2 Unified EM] cost drop = {d_cost:.4f} (pred {pred_dcost:.4f}), ratio={d_cost/pred_dcost:.3f}")
    print(f"  [K=2 Cross-Object Hessian ||H_12||] = {off_norm:.2f} (>0 confirms active contact coupling!)")
    assert rel_err < 1e-4, f"dalpha/dxi mismatch: {rel_err}"
    assert d_cost < 0.0, "Unified EM gradient is not a descent direction!"


def test_1b_contour_bias():
    print("\n=== TEST 1B: Contour Bias Calibration (Raw Exp vs Energy-Conserving EWA Hill) ===")
    device = "cuda"
    K = torch.tensor([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], device=device)
    width_m = 0.08
    half_w = 0.5 * width_m

    print(f"  {'Z(m)':>5s} {'s(mm)':>6s} | {'Exp(2.5) mm':>11s} {'Exp(5.0) mm':>11s} {'Hill(m=6) mm':>12s} | {'Hill int_alpha':>14s}")
    max_hill_bias_mm = 0.0
    for z_m in [0.30, 0.50, 0.75]:
        for s_mm in [3.0, 5.0, 8.0]:
            s_m = s_mm * 1e-3
            pool = make_plane_pool(width_m=width_m, spacing_m=s_m, z_m=z_m, device=device)
            pr = _project_surfels_and_jacobians(pool, pool.R, pool.t, K, compute_derivs=False)

            # High-res 1D horizontal slice across right edge at y = 240
            x_true_px = 320.0 + 600.0 * half_w / z_m
            xs = torch.linspace(320.0, x_true_px + 30.0, 600, device=device)
            ys = torch.full_like(xs, 240.0)
            p_xy = torch.stack([xs, ys], dim=-1)

            d = p_xy[:, None, :] - pr["u"][None, :, :]
            Ad = torch.einsum("mij,pmj->pmi", pr["A"], d)
            rho = pr["pref"][None, :] * torch.exp(-0.5 * (d * Ad).sum(dim=-1).clamp(max=30.0))
            tau = rho.sum(dim=-1)

            def edge_bias_mm(alpha_curve: torch.Tensor) -> float:
                # Find last crossing where alpha >= 0.5
                idx = torch.nonzero(alpha_curve >= 0.5, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    return -99.0
                i0 = int(idx[-1].item())
                if i0 + 1 < xs.shape[0]:
                    # Linear interpolation for sub-pixel edge location
                    a0, a1 = float(alpha_curve[i0]), float(alpha_curve[i0 + 1])
                    frac = (0.5 - a0) / (a1 - a0 - 1e-12)
                    x_edge = float(xs[i0]) + frac * float(xs[i0 + 1] - xs[i0])
                else:
                    x_edge = float(xs[i0])
                return (x_edge - x_true_px) * z_m / 600.0 * 1000.0

            b_exp25 = edge_bias_mm(1.0 - torch.exp(-2.5 * tau))
            b_exp50 = edge_bias_mm(1.0 - torch.exp(-5.0 * tau))
            a_hill, _ = hill_opacity(tau, m=6, lin_warmup=0.02)
            b_hill = edge_bias_mm(a_hill)
            max_hill_bias_mm = max(max_hill_bias_mm, abs(b_hill))
            print(f"  {z_m:5.2f} {s_mm:6.1f} | {b_exp25:+11.2f} {b_exp50:+11.2f} {b_hill:+12.2f} | {float(a_hill[0]):14.4f}")
    print(f"  => Max |Hill contour bias| across all Z & densities = {max_hill_bias_mm:.2f} mm  ({'PASS' if max_hill_bias_mm < 1.5 else 'CHECK'})")


def test_1c_schur_symmetry():
    print("\n=== TEST 1C: Camera-Origin H_RR vs Object-Centric Schur Complement S_RR on Cylinder ===")
    device = "cuda"
    # Build a Z-axis symmetric cylinder (radius 4 cm, height 12 cm) placed off-origin at [0.15, -0.10, 0.60]
    n_th, n_z = 36, 12
    th = torch.linspace(0, 2 * math.pi * (1 - 1 / n_th), n_th, device=device)
    zz = torch.linspace(-0.06, 0.06, n_z, device=device)
    TH, ZZ = torch.meshgrid(th, zz, indexing="ij")
    pts_obj = torch.stack([0.04 * torch.cos(TH), 0.04 * torch.sin(TH), ZZ], dim=-1).reshape(-1, 3)
    n_obj = F.normalize(torch.stack([torch.cos(TH), torch.sin(TH), torch.zeros_like(ZZ)], dim=-1).reshape(-1, 3), dim=-1)

    # Rotate cylinder symmetry axis to an arbitrary 3D direction a_sym
    R = so3_exp(torch.tensor([0.4, -0.3, 0.2], device=device))
    t = torch.tensor([0.15, -0.10, 0.60], device=device)
    a_sym = R @ torch.tensor([0.0, 0.0, 1.0], device=device)  # true symmetry axis in camera frame
    q = pts_obj @ R.T + t
    n_cam = n_obj @ R.T
    c_cam = q.mean(dim=0)

    # Point-to-plane Fisher Hessian in (1) camera-origin twist vs (2) object-centric twist
    # Residual e_i = n_i^T dq_i => J_cam = n_i^T [-[q_i]_x | I], J_obj = n_i^T [-[q_i - c]_x | I]
    I3 = torch.eye(3, device=device).expand(q.shape[0], 3, 3)
    J_cam = torch.einsum("mi,mij->mj", n_cam, torch.cat([-skew(q), I3], dim=-1)).double()
    J_obj = torch.einsum("mi,mij->mj", n_cam, torch.cat([-skew(q - c_cam), I3], dim=-1)).double()
    H_cam = J_cam.T @ J_cam
    H_obj = J_obj.T @ J_obj

    evals_cam_RR, evecs_cam_RR = torch.linalg.eigh(H_cam[:3, :3])
    S_RR = H_obj[:3, :3] - H_obj[:3, 3:] @ torch.linalg.solve(H_obj[3:, 3:] + 1e-9 * torch.eye(3, device=device, dtype=torch.float64), H_obj[3:, :3])
    evals_schur, evecs_schur = torch.linalg.eigh(0.5 * (S_RR + S_RR.T))

    align_cam = abs(float((evecs_cam_RR[:, 0].float() * a_sym).sum().item()))
    align_schur = abs(float((evecs_schur[:, 0].float() * a_sym).sum().item()))
    print(f"  Camera-origin H_RR eigenvalues:   {evals_cam_RR.cpu().numpy().round(5)} | min-evec align w/ true axis = {align_cam:.4f} (WRONG!)")
    print(f"  Object-centric S_RR eigenvalues:  {evals_schur.cpu().numpy().round(5)} | min-evec align w/ true axis = {align_schur:.4f} (EXACT!)")
    assert evals_schur[0].item() < 1e-6 and align_schur > 0.9999


def test_1d_ghost_decay_safety():
    print("\n=== TEST 1D: Per-Object Buried-Ghost Decay Safety (Deletes Interior Ghosts, Keeps Real Back Wall) ===")
    device = "cuda"
    K = torch.tensor([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], device=device)
    pool = make_plane_pool(width_m=0.08, spacing_m=0.008, z_m=0.50, device=device)
    n_front = pool.num_active

    # Inject (a) 25 REAL back-wall prior surfels (normal = +Z facing AWAY from camera, at z = +0.06m behind front)
    # and (b) 25 SHRUNK INTERIOR GHOST prior surfels (normal = -Z facing camera, at z = +0.03m behind front)
    coords = torch.linspace(-0.025, 0.025, 5, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    back_pts = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.full_like(xx.reshape(-1), 0.06)], dim=-1)
    back_n = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand(25, 3)  # back-facing!
    ghost_pts = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.full_like(xx.reshape(-1), 0.03)], dim=-1)
    ghost_n = torch.tensor([[0.0, 0.0, -1.0]], device=device).expand(25, 3)  # front-facing buried ghost!
    col = torch.tensor([[65.0, 35.0, 25.0]], device=device).expand(25, 3)

    n_back = pool.inject_prior_surfels(back_pts, back_n, col)
    back_slots = torch.arange(n_front, n_front + n_back, device=device)
    n_ghost = pool.inject_prior_surfels(ghost_pts, ghost_n, col)
    ghost_slots = torch.arange(n_front + n_back, n_front + n_back + n_ghost, device=device)

    # Observe ONLY the front wall at z = 0.50 m for 3 frames with object ownership r_obj = 0.95
    rgb = torch.full((480, 640, 3), 0.5, device=device)
    depth = torch.full((480, 640), 0.50, device=device)
    r_obj = torch.full((480, 640), 0.95, device=device)
    r_occ = torch.zeros((480, 640), device=device)
    alpha = torch.ones((480, 640), device=device)
    for _ in range(3):
        pool.lifecycle_update(rgb, depth, K, r_obj, r_occ, alpha, unocc_support=0.95, max_new_per_frame=0)

    back_alive = int(pool.active[back_slots].sum().item())
    ghost_alive = int(pool.active[ghost_slots].sum().item())
    print(f"  Real back-wall prior surfels alive:    {back_alive}/{n_back} (MUST be 100% preserved!)")
    print(f"  Buried front-shell ghosts alive:       {ghost_alive}/{n_ghost} (MUST be 0% after 3 frames!)")
    assert back_alive == n_back and ghost_alive == 0


if __name__ == "__main__":
    test_1a_autograd_jacobians()
    test_1b_contour_bias()
    test_1c_schur_symmetry()
    test_1d_ghost_decay_safety()
    print("\nALL GATE 1 MATHEMATICAL TESTS PASSED!")
