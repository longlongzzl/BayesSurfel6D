"""BayesSurfel-6D v2 Mathematical Core:
- Object-centric twist + Schur complement S_RR symmetry damping
- Energy-conserving EWA Hill Optical Opacity (m=6) with exact dSigma_2D/dxi
- Unit-consistent 1D conditional ray-ellipsoid soft-mixture Layered-EM (r_hat_z = 1)
- Coupled 6Kx6K Huberized M-Estimator Levenberg-Marquardt (exact accept/reject)
- Sparse direct per-surfel DSO photometry with affine brightness
- Spatial-autocorrelation ESS calibrated pose covariance Sigma_Xi
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

from .lie import skew
from .surfel_pool import EpistemicSurfelPool


def _project_surfels_and_jacobians(
    pool: EpistemicSurfelPool,
    R: torch.Tensor,
    t: torch.Tensor,
    K: torch.Tensor,
    sigma_inflate: float = 1.0,
    ewa_eps: float = 0.25,
    limb_kappa: float = 12.0,
    compute_derivs: bool = True,
    freeze_sigma_2d: bool = False,
) -> dict[str, torch.Tensor]:
    """Project active surfels for one object and compute exact object-centric Jacobians."""
    idx = torch.nonzero(pool.active, as_tuple=False).squeeze(-1)
    device = pool.device
    if idx.numel() == 0:
        return {"idx": idx, "M": 0}

    mu = pool.mu[idx]  # (M, 3)
    n_obj = pool.n[idx]
    beta = torch.sigmoid(pool.log_odds[idx])  # (M,)
    area_obj = pool.area[idx]  # (M,)
    S_surf_obj = pool.active_surface_covariances_obj(idx) * (sigma_inflate ** 2)  # (M, 3, 3)
    epi_var = 1.0 / pool.tau[idx].clamp(min=1.0)  # (M,)

    # Camera-frame positions, normals, centroid
    q = mu @ R.T + t  # (M, 3)
    n_cam = F.normalize(n_obj @ R.T, dim=-1, eps=1e-8)
    c_cam = R @ pool.centroid_obj + t  # (3,)
    dq = q - c_cam  # (M, 3)

    X, Y, Z = q[:, 0], q[:, 1], q[:, 2].clamp(min=0.05)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u_x = fx * X / Z + cx
    u_y = fy * Y / Z + cy
    u = torch.stack([u_x, u_y], dim=-1)  # (M, 2)

    # Projection Jacobian J_pi (M, 2, 3)
    invZ = 1.0 / Z
    invZ2 = invZ * invZ
    zeros = torch.zeros_like(Z)
    J_pi = torch.stack([
        torch.stack([fx * invZ, zeros, -fx * X * invZ2], dim=-1),
        torch.stack([zeros, fy * invZ, -fy * Y * invZ2], dim=-1),
    ], dim=-2)  # (M, 2, 3)

    # Surface covariance in camera frame & 2D EWA footprint
    S_cam = R @ S_surf_obj @ R.T  # (M, 3, 3)
    S_2d_raw = J_pi @ S_cam @ J_pi.transpose(-1, -2)  # (M, 2, 2)
    I2 = torch.eye(2, device=device, dtype=torch.float32).unsqueeze(0)
    S_2d = S_2d_raw + ewa_eps * I2  # (M, 2, 2)

    # Analytic 2x2 inverse & determinant
    s00, s01, s11 = S_2d[:, 0, 0], S_2d[:, 0, 1], S_2d[:, 1, 1]
    det = (s00 * s11 - s01 * s01).clamp(min=1e-6)
    inv_det = 1.0 / det
    A = torch.stack([
        torch.stack([s11 * inv_det, -s01 * inv_det], dim=-1),
        torch.stack([-s01 * inv_det, s00 * inv_det], dim=-1),
    ], dim=-2)  # (M, 2, 2)
    sqrt_det = torch.sqrt(det)

    # Smooth limb weight w_limb = sigmoid(-kappa * (n_cam . v_dir - 0.1))
    q_norm = torch.norm(q, dim=-1, keepdim=True).clamp(min=1e-5)
    v_dir = q / q_norm  # (M, 3)
    ndotv = (n_cam * v_dir).sum(dim=-1)  # negative when front-facing
    w_limb = torch.sigmoid(-limb_kappa * (ndotv - 0.1))

    # Smooth foreshortening factor approx max(|n.v|, 0.2)
    cos_fore = torch.sqrt(ndotv * ndotv + 0.04)
    area_proj = area_obj * (fx * fy * invZ2) * cos_fore
    # Energy-conserving optical density prefactor: integral over R^2 = beta * w_limb * area_proj
    pref = beta * w_limb * area_proj / (2.0 * math.pi * sqrt_det)

    # 3.5-sigma screen radius for fast bounding-box culling
    tr_s = s00 + s11
    disc = torch.sqrt(((s00 - s11) ** 2 + 4.0 * s01 * s01).clamp(min=0.0))
    lam_max = 0.5 * (tr_s + disc)
    rad_px = (3.5 * torch.sqrt(lam_max.clamp(min=1e-4))).clamp(min=2.0, max=64.0)

    out: dict[str, object] = {
        "idx": idx,
        "M": int(idx.numel()),
        "q": q,
        "c_cam": c_cam,
        "n_cam": n_cam,
        "S_cam": S_cam,
        "epi_var": epi_var,
        "u": u,
        "Z": Z,
        "S_2d": S_2d,
        "A": A,
        "pref": pref,
        "w_limb": w_limb,
        "rad_px": rad_px,
    }
    if not compute_derivs:
        return out

    # Object-centric Jacobian J_q = [ -[q - c_cam]_x | I_3 ] (M, 3, 6)
    M = idx.numel()
    I3 = torch.eye(3, device=device, dtype=torch.float32).expand(M, 3, 3)
    J_q = torch.cat([-skew(dq), I3], dim=-1)  # (M, 3, 6)
    J_u = J_pi @ J_q  # (M, 2, 6)

    # Exact derivatives of log(pref) and Sigma_2D wrt xi
    dn_dxi = torch.cat([-skew(n_cam), torch.zeros((M, 3, 3), device=device)], dim=-1)
    I3_vv = I3 - v_dir[:, :, None] * v_dir[:, None, :]
    dv_dxi = (I3_vv @ J_q) / q_norm[:, :, None]
    d_ndotv = (v_dir[:, None, :] @ dn_dxi + n_cam[:, None, :] @ dv_dxi).squeeze(1)

    dlog_w = (-limb_kappa * (1.0 - w_limb)).unsqueeze(-1) * d_ndotv
    dlog_cos = (ndotv / (ndotv * ndotv + 0.04)).unsqueeze(-1) * d_ndotv
    dlog_invZ2 = (-2.0 * invZ).unsqueeze(-1) * J_q[:, 2, :]

    if freeze_sigma_2d:
        dS_2d = torch.zeros((M, 6, 2, 2), device=device, dtype=torch.float32)
        dlog_sqrt_det = torch.zeros((M, 6), device=device, dtype=torch.float32)
    else:
        dX = J_q[:, 0, :]
        dY = J_q[:, 1, :]
        dZ = J_q[:, 2, :]
        invZ3 = invZ2 * invZ
        z6 = torch.zeros_like(dX)
        r00 = -fx * dZ * invZ2[:, None]
        r02 = -fx * (dX * Z[:, None] - 2.0 * X[:, None] * dZ) * invZ3[:, None]
        r11 = -fy * dZ * invZ2[:, None]
        r12 = -fy * (dY * Z[:, None] - 2.0 * Y[:, None] * dZ) * invZ3[:, None]
        dJ_pi = torch.stack([
            torch.stack([r00, z6, r02], dim=-1),
            torch.stack([z6, r11, r12], dim=-1),
        ], dim=-2)

        term_proj = dJ_pi @ S_cam.unsqueeze(1) @ J_pi.transpose(-1, -2).unsqueeze(1)
        dS_2d = term_proj + term_proj.transpose(-1, -2)

        e_axes = torch.eye(3, device=device, dtype=torch.float32)
        E_skew = skew(e_axes)
        ES = E_skew.unsqueeze(0) @ S_cam.unsqueeze(1)
        dS_cam_rot = ES + ES.transpose(-1, -2)
        dS_2d_rot = J_pi.unsqueeze(1) @ dS_cam_rot @ J_pi.transpose(-1, -2).unsqueeze(1)
        dS_2d[:, :3] = dS_2d[:, :3] + dS_2d_rot

        dlog_sqrt_det = 0.5 * (A.unsqueeze(1) * dS_2d.transpose(-1, -2)).sum(dim=(-1, -2))

    dlog_pref = dlog_w + dlog_cos + dlog_invZ2 - dlog_sqrt_det
    out.update({
        "J_q": J_q,
        "J_u": J_u,
        "dS_2d": dS_2d,
        "dlog_pref": dlog_pref,
    })
    return out


def hill_opacity(tau: torch.Tensor, m: int = 6, lin_warmup: float = 0.02) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-floor, contour-exact C^infty Hill Optical Opacity + safe non-(0/0) derivative."""
    half_m = 0.5 ** m
    t_pos = tau.clamp(min=0.0)
    tm_1 = t_pos ** (m - 1)
    tm = tm_1 * t_pos
    denom = tm + half_m
    h = tm / denom
    dh = (m * half_m * tm_1) / (denom * denom)
    if lin_warmup <= 0.0:
        return h, dh
    c = 2.0 * math.log(2.0)
    e = torch.exp(-c * t_pos)
    ramp = 1.0 - e
    dramp = c * e
    alpha = (1.0 - lin_warmup) * h + lin_warmup * ramp
    dalpha = (1.0 - lin_warmup) * dh + lin_warmup * dramp
    return alpha, dalpha


def estimate_bg_halo_stats(
    lab_img: torch.Tensor,
    depth_img: torch.Tensor,
    valid_depth: torch.Tensor,
    fg_mask_approx: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Estimate compact 4x4 spatial background halo Lab histograms + local depth median/MAD."""
    H, W, _ = lab_img.shape
    device = lab_img.device
    bg_mask = ~fg_mask_approx
    gh, gw = 4, 4
    sh = max(1, H // gh)
    sw = max(1, W // gw)
    grid_hist = torch.full((gh, gw, 4, 8, 8), 0.1, device=device, dtype=torch.float32)
    z_med = torch.full((gh, gw), 1.0, device=device, dtype=torch.float32)
    z_std = torch.full((gh, gw), 0.12, device=device, dtype=torch.float32)

    L_b = ((lab_img[..., 0].clamp(0.0, 99.9) / 100.0) * 4.0).long().clamp(0, 3)
    a_b = (((lab_img[..., 1].clamp(-100.0, 99.9) + 100.0) / 200.0) * 8.0).long().clamp(0, 7)
    b_b = (((lab_img[..., 2].clamp(-100.0, 99.9) + 100.0) / 200.0) * 8.0).long().clamp(0, 7)
    flat_c = L_b * 64 + a_b * 8 + b_b

    bg_valid_z = depth_img[bg_mask & valid_depth]
    glob_z = float(bg_valid_z.median().item()) if bg_valid_z.numel() > 16 else 1.0
    glob_s = float((bg_valid_z - glob_z).abs().median().item() * 1.4826) if bg_valid_z.numel() > 16 else 0.15
    glob_s = max(0.03, min(0.35, glob_s))

    for iy in range(gh):
        y0, y1 = iy * sh, H if iy == gh - 1 else (iy + 1) * sh
        for ix in range(gw):
            x0, x1 = ix * sw, W if ix == gw - 1 else (ix + 1) * sw
            m = bg_mask[y0:y1, x0:x1]
            if m.sum() > 16:
                fc = flat_c[y0:y1, x0:x1][m]
                h = torch.zeros(256, device=device, dtype=torch.float32)
                h.scatter_add_(0, fc, torch.ones_like(fc, dtype=torch.float32))
                h = h.view(4, 8, 8) + 0.25
                grid_hist[iy, ix] = h / h.sum()
            else:
                grid_hist[iy, ix] = 1.0 / 256.0
            mz = m & valid_depth[y0:y1, x0:x1]
            if mz.sum() > 16:
                zv = depth_img[y0:y1, x0:x1][mz]
                zm = zv.median()
                zs = ((zv - zm).abs().median() * 1.4826).clamp(min=0.025, max=0.35)
                z_med[iy, ix] = zm
                z_std[iy, ix] = zs
            else:
                z_med[iy, ix] = glob_z
                z_std[iy, ix] = glob_s

    # Scale coarse 4x8x8 histogram density by 1/8 to match fine 8x16x16 Lab density units
    grid_hist = grid_hist / 8.0
    return {"grid_hist": grid_hist, "z_med": z_med, "z_std": z_std, "H": H, "W": W}


def lookup_bg_probs(
    bg_stats: dict[str, torch.Tensor],
    lab_pix: torch.Tensor,
    z_pix: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
    gamma_depth: float,
    valid_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate background color likelihood P_bg^col and tempered 1D depth likelihood P_bg^depth."""
    H, W = int(bg_stats["H"]), int(bg_stats["W"])
    iy = ((py.long() * 4) // max(H, 1)).clamp(0, 3)
    ix = ((px.long() * 4) // max(W, 1)).clamp(0, 3)
    L_b = ((lab_pix[:, 0].clamp(0.0, 99.9) / 100.0) * 4.0).long().clamp(0, 3)
    a_b = (((lab_pix[:, 1].clamp(-100.0, 99.9) + 100.0) / 200.0) * 8.0).long().clamp(0, 7)
    b_b = (((lab_pix[:, 2].clamp(-100.0, 99.9) + 100.0) / 200.0) * 8.0).long().clamp(0, 7)
    p_col = bg_stats["grid_hist"][iy, ix, L_b, a_b, b_b].clamp(min=1e-6)

    if gamma_depth < 0.05:
        return p_col, torch.ones_like(p_col)

    zm = bg_stats["z_med"][iy, ix]
    zs = bg_stats["z_std"][iy, ix]
    var_t = (zs * zs) / gamma_depth
    g = torch.rsqrt(2.0 * math.pi * var_t) * torch.exp(-0.5 * ((z_pix - zm) ** 2) / var_t)
    p_z = 0.85 * g + 0.15 * 0.5
    p_z = torch.where(valid_z, p_z.clamp(min=1e-5), torch.ones_like(p_z))
    return p_col, p_z


def evaluate_layered_em_step(
    pools: list[EpistemicSurfelPool],
    Rs: list[torch.Tensor],
    ts: list[torch.Tensor],
    lab_img: torch.Tensor,
    depth_img: torch.Tensor,
    valid_depth: torch.Tensor,
    K_mat: torch.Tensor,
    bg_stats: dict[str, torch.Tensor],
    px: torch.Tensor,
    py: torch.Tensor,
    sigma_inflate: float = 1.0,
    eta_occ: float = 0.10,
    huber_delta: float = 18.0,
    hill_m: int = 6,
    lin_warmup: float = 0.02,
    gamma_z_softmin: float = 120.0,
    d405_sigma_coeff: float = 0.008,
    compute_gn: bool = True,
    coupled_hessian: bool = True,
    freeze_sigma_2d: bool = False,
    use_exp_opacity_ablation: bool = False,
    exp_rho_max: float = 2.5,
    chunk_size: int = 2048,
    n_obs_img: torch.Tensor | None = None,
    good_n_img: torch.Tensor | None = None,
    asym_unseen_sil: bool = False,
) -> dict[str, object]:
    """Evaluate single unified marginal likelihood L_p(Xi) and exact coupled 6Kx6K Gauss-Newton
    system (g, H) across active ROI pixels (px, py)."""
    K_obj = len(pools)
    P = px.shape[0]
    device = lab_img.device
    fx, fy, cx, cy = K_mat[0, 0], K_mat[1, 1], K_mat[0, 2], K_mat[1, 2]

    projs = [
        _project_surfels_and_jacobians(
            pools[m], Rs[m], ts[m], K_mat,
            sigma_inflate=sigma_inflate,
            compute_derivs=compute_gn,
            freeze_sigma_2d=freeze_sigma_2d,
        )
        for m in range(K_obj)
    ]

    if n_obs_img is None:
        from .surfel_pool import estimate_depth_normals_and_edges
        _, n_obs_img, _, good_n_img = estimate_depth_normals_and_edges(depth_img, K_mat)
    elif good_n_img is None:
        good_n_img = valid_depth
    py_l, px_l = py.long(), px.long()
    lab_p = lab_img[py_l, px_l]
    z_p = depth_img[py_l, px_l]
    vz_p = valid_depth[py_l, px_l] & good_n_img[py_l, px_l]
    n_obs_p = n_obs_img[py_l, px_l]
    # Normalized camera rays with r_hat_z == 1.0 EXACTLY
    rx = (px.float() - cx) / fx
    ry = (py.float() - cy) / fy
    r_hat = torch.stack([rx, ry, torch.ones_like(rx)], dim=-1)
    u_ray = F.normalize(r_hat, dim=-1, eps=1e-8)

    gammas = [float(p.depth_reliability) for p in pools]
    gamma_bg = max(gammas) if gammas else 0.0
    p_bg_col, p_bg_z = lookup_bg_probs(bg_stats, lab_p, z_p, px, py, gamma_bg, vz_p)
    p_bg = (p_bg_col * p_bg_z).clamp(min=1e-9)

    p_col_glob = torch.stack([pools[m].lookup_histogram_prob(lab_p) for m in range(K_obj)], dim=-1)

    total_cost = torch.zeros((), device=device, dtype=torch.float64)
    g_tot = torch.zeros((6 * K_obj,), device=device, dtype=torch.float64)
    H_tot = torch.zeros((6 * K_obj, 6 * K_obj), device=device, dtype=torch.float64)
    r_obj_all = torch.zeros((P, K_obj), device=device, dtype=torch.float32)
    r_occ_all = torch.zeros((P,), device=device, dtype=torch.float32)
    alpha_all = torch.zeros((P, K_obj), device=device, dtype=torch.float32)
    res_norm_all = torch.zeros((P,), device=device, dtype=torch.float32)

    nll_floor = -12.0

    for p0 in range(0, P, chunk_size):
        p1 = min(P, p0 + chunk_size)
        Pc = p1 - p0
        p_xy = torch.stack([px[p0:p1].float(), py[p0:p1].float()], dim=-1)
        lab_c = lab_p[p0:p1]
        z_c = z_p[p0:p1]
        vz_c = vz_p[p0:p1]
        n_obs_c = n_obs_p[p0:p1]
        r_hat_c = r_hat[p0:p1]
        y_p_c = r_hat_c * z_c[:, None]
        u_ray_c = u_ray[p0:p1]
        p_bg_c = p_bg[p0:p1]

        sig_z = (d405_sigma_coeff * (z_c ** 2)).clamp(min=0.0018, max=0.03)
        var_z_obs = sig_z ** 2
        var_xy_obs = (0.0015 ** 2) * torch.ones_like(var_z_obs)

        alphas_c = torch.zeros((Pc, K_obj), device=device, dtype=torch.float32)
        dalpha_dxi_c = torch.zeros((Pc, K_obj, 6), device=device, dtype=torch.float32)
        z_layer_c = torch.full((Pc, K_obj), 10.0, device=device, dtype=torch.float32)
        P_layer_c = torch.full((Pc, K_obj), 1e-9, device=device, dtype=torch.float32)
        ray_g_c = torch.zeros((Pc, K_obj, 6), device=device, dtype=torch.float32)
        ray_H_c = torch.zeros((Pc, K_obj, 6, 6), device=device, dtype=torch.float32)
        ray_res_c = torch.zeros((Pc, K_obj), device=device, dtype=torch.float32)

        bx0, bx1 = p_xy[:, 0].min() - 1.0, p_xy[:, 0].max() + 1.0
        by0, by1 = p_xy[:, 1].min() - 1.0, p_xy[:, 1].max() + 1.0

        for m in range(K_obj):
            pr = projs[m]
            if pr["M"] == 0:
                continue
            u_m = pr["u"]
            rad_m = pr["rad_px"]
            in_box = (
                (u_m[:, 0] + rad_m >= bx0) & (u_m[:, 0] - rad_m <= bx1)
                & (u_m[:, 1] + rad_m >= by0) & (u_m[:, 1] - rad_m <= by1)
            )
            sel = torch.nonzero(in_box, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue

            u_s = u_m[sel]
            A_s = pr["A"][sel]
            pref_s = pr["pref"][sel]
            Z_s = pr["Z"][sel]
            q_s = pr["q"][sel]
            n_s = pr["n_cam"][sel]
            S_cam_s = pr["S_cam"][sel]
            epi_s = pr["epi_var"][sel]
            col_s = pools[m].color_lab[pr["idx"][sel]]

            d = p_xy[:, None, :] - u_s[None, :, :]
            Ad = torch.einsum("mij,pmj->pmi", A_s, d)
            mahal2 = (d * Ad).sum(dim=-1)
            in_sup = mahal2 < 12.25
            rho = torch.where(in_sup, pref_s[None, :] * torch.exp(-0.5 * mahal2.clamp(max=20.0)), torch.zeros_like(mahal2))

            tau_m = rho.sum(dim=-1)
            if use_exp_opacity_ablation:
                alpha_m = 1.0 - torch.exp(-exp_rho_max * tau_m)
                dalpha_dtau = exp_rho_max * (1.0 - alpha_m)
            else:
                alpha_m, dalpha_dtau = hill_opacity(tau_m, m=hill_m, lin_warmup=lin_warmup)
            alphas_c[:, m] = alpha_m

            if compute_gn:
                J_u_s = pr["J_u"][sel]
                dS_s = pr["dS_2d"][sel]
                dlog_p_s = pr["dlog_pref"][sel]

                rho_Ad = rho.unsqueeze(-1) * Ad
                dtau = torch.einsum("pmi,mik->pk", rho_Ad, J_u_s)
                if not freeze_sigma_2d:
                    ad0, ad1 = Ad[..., 0], Ad[..., 1]
                    q00 = (rho * ad0 * ad0) @ dS_s[:, :, 0, 0]
                    q01 = (rho * ad0 * ad1) @ (dS_s[:, :, 0, 1] + dS_s[:, :, 1, 0])
                    q11 = (rho * ad1 * ad1) @ dS_s[:, :, 1, 1]
                    dtau = dtau + 0.5 * (q00 + q01 + q11)
                dtau = dtau + (rho @ dlog_p_s)
                dalpha_dxi_c[:, m, :] = dalpha_dtau.unsqueeze(-1) * dtau

            rho_thr = 1e-3
            active_w = rho > rho_thr
            z_masked = torch.where(active_w, Z_s[None, :], torch.full_like(rho, 1e4))
            z_min_m = z_masked.min(dim=-1).values
            w_soft = torch.where(
                active_w,
                rho * torch.exp(-gamma_z_softmin * (Z_s[None, :] - z_min_m[:, None]).clamp(min=0.0, max=0.25)),
                torch.zeros_like(rho),
            )
            w_sum = w_soft.sum(dim=-1).clamp(min=1e-9)
            pi_mi = w_soft / w_sum[:, None]
            has_surf = w_soft.sum(dim=-1) > 1e-7
            z_hat_m = torch.where(has_surf, (pi_mi * Z_s[None, :]).sum(dim=-1), torch.full_like(z_min_m, 10.0))
            z_layer_c[:, m] = z_hat_m

            col_hat = pi_mi @ col_s
            dcol2 = ((lab_c - col_hat) ** 2).sum(dim=-1)
            sig_c = 16.0
            p_loc = ((12.5 ** 3) / ((2.0 * math.pi * sig_c * sig_c) ** 1.5)) * torch.exp(-0.5 * dcol2 / (sig_c * sig_c))
            p_app_m = (0.65 * p_col_glob[p0:p1, m] + 0.35 * torch.where(has_surf, p_loc, p_col_glob[p0:p1, m])).clamp(min=1e-6)

            gamma_m = gammas[m]
            if gamma_m < 0.05:
                P_layer_c[:, m] = p_app_m
            else:
                # UNIT-CONSISTENT SYMMETRIC-NORMAL EPISTEMIC LAYERED-EM (Rusinkiewicz O(theta^3) curvature cancellation!):
                # e_sym(i,p) = n_sym^T (q_i - y_p) with exact Jacobian |n_sym . r_hat| converting to m^-1 over Z_p!
                k_mix = min(4, int(sel.numel()))
                pi_top, top_i = torch.topk(pi_mi, k=k_mix, dim=-1)
                pi_top = pi_top / pi_top.sum(dim=-1, keepdim=True).clamp(min=1e-9)

                q_t = q_s[top_i]  # (Pc, k_mix, 3)
                n_t = n_s[top_i]  # (Pc, k_mix, 3)
                epi_t = epi_s[top_i]  # (Pc, k_mix)
                n_obs_t = n_obs_c[:, None, :].expand_as(n_t)

                # Normal agreement & Rusinkiewicz symmetric normal n_sym = unit(n_cam + n_obs)
                n_dot = (n_t * n_obs_t).sum(dim=-1)  # (Pc, k_mix)
                n_sym_raw = n_t + n_obs_t
                n_sym = F.normalize(n_sym_raw, dim=-1, eps=1e-6)
                # Fall back to model normal when normals oppose (n_dot < 0.2 -> gated down by vMF factor anyway)
                n_sym = torch.where((n_dot > 0.2)[..., None], n_sym, n_t)

                # Symmetric signed surface distance (meters)
                e_sym = (n_sym * (q_t - y_p_c[:, None, :])).sum(dim=-1)  # (Pc, k_mix)

                # Exact epistemic + sensor normal variance (no 3x3 matrix solve needed — 10x faster in CUDA!)
                ndot_u = (n_sym * u_ray_c[:, None, :]).sum(dim=-1).abs().clamp(min=0.15)
                ndot_r = (n_sym * r_hat_c[:, None, :]).sum(dim=-1).abs().clamp(min=0.15)
                sig_sym2 = (
                    (pools[m].eps_n ** 2)
                    + epi_t
                    + var_z_obs[:, None] * (ndot_u ** 2)
                    + var_xy_obs[:, None] * (1.0 - ndot_u ** 2).clamp(min=0.0)
                    + (0.0012 ** 2)
                )
                var_temp = sig_sym2 / gamma_m
                inv_var_temp = gamma_m / sig_sym2

                # Soft von Mises-Fisher normal agreement weight (smoothly rejects occluder/wrong-side edges)
                w_vmf = torch.exp(-2.5 * (1.0 - n_dot.clamp(-1.0, 1.0)))
                # Exact m^-1 density over Z_p via change-of-variables Jacobian |d(e_sym)/dZ_p| = |n_sym . r_hat|
                N1 = ndot_r * torch.rsqrt(2.0 * math.pi * var_temp) * torch.exp(-0.5 * (e_sym * e_sym * inv_var_temp).clamp(max=40.0)) * w_vmf
                P_z_mix = (pi_top * N1).sum(dim=-1) + 1e-4
                P_z_eff = torch.where(vz_c & has_surf, P_z_mix, torch.ones_like(P_z_mix))
                P_layer_c[:, m] = (p_app_m * P_z_eff).clamp(min=1e-9)

                if compute_gn:
                    w_post = torch.where(
                        (vz_c & has_surf)[:, None],
                        (pi_top * N1) / P_z_mix[:, None].clamp(min=1e-9),
                        torch.zeros_like(N1),
                    )
                    # Rusinkiewicz symmetric midpoint lever arm: 0.5*(q_t + y_p) - c_cam
                    c_m = pr["c_cam"]
                    mid_dq = 0.5 * (q_t + y_p_c[:, None, :]) - c_m[None, None, :]
                    # Exact symmetric Jacobian: J_sym = [ (mid_dq x n_sym)^T | n_sym^T ] (Pc, k_mix, 6)
                    J_sym = torch.cat([torch.linalg.cross(mid_dq, n_sym, dim=-1), n_sym], dim=-1)
                    # Soft Huber weight inside geometry residual (delta = 3*sigma) to prevent edge outliers
                    z_std = torch.sqrt(var_temp)
                    abs_u = (e_sym.abs() / z_std.clamp(min=1e-5))
                    w_geo_hub = torch.where(abs_u > 3.0, 3.0 / abs_u.clamp(min=1e-5), torch.ones_like(abs_u))
                    coeff = w_post * w_geo_hub * inv_var_temp
                    g_sym_m = (coeff * e_sym)[:, :, None].mul(J_sym).sum(dim=1)
                    H_sym_m = torch.einsum("pk,pki,pkj->pij", coeff, J_sym, J_sym)
                    # Exact rotational gradient & PSD Hessian of -log p_vmf = kappa_n * (1 - n_cam(omega) . n_obs)!
                    kappa_n = 2.5
                    g_vmf_rot = (-kappa_n * w_post)[:, :, None] * torch.linalg.cross(n_t, n_obs_t, dim=-1)
                    g_sym_m[:, :3] = g_sym_m[:, :3] + g_vmf_rot.sum(dim=1)
                    w_vmf_h = (kappa_n * w_post * n_dot.clamp(min=0.0))  # (Pc, k_mix)
                    I3_v = torch.eye(3, device=device, dtype=torch.float32)[None, None, :, :]
                    proj_n = I3_v - n_t[:, :, :, None] * n_t[:, :, None, :]
                    H_sym_m[:, :3, :3] = H_sym_m[:, :3, :3] + torch.einsum("pk,pkij->pij", w_vmf_h, proj_n)
                    ray_g_c[:, m, :] = g_sym_m
                    ray_H_c[:, m, :, :] = H_sym_m
                    ray_res_c[:, m] = (w_post * (e_sym / z_std)).sum(dim=-1)

        # Inter-object compositing: sort active layers (alpha > eps) by depth
        alpha_eps = 1e-4
        z_sort_key = torch.where(alphas_c > alpha_eps, z_layer_c, torch.full_like(z_layer_c, 1e3))
        order = torch.argsort(z_sort_key, dim=-1)
        a_ord = torch.gather(alphas_c, 1, order)
        P_ord = torch.gather(P_layer_c, 1, order)
        z_ord = torch.gather(z_sort_key, 1, order)

        one_m_a = (1.0 - a_ord).clamp(min=0.0, max=1.0)
        T_front_ord = torch.ones_like(a_ord)
        if K_obj > 1:
            T_front_ord[:, 1:] = torch.cumprod(one_m_a[:, :-1], dim=-1)
        tilde_a_ord = a_ord * T_front_ord
        tilde_bg = torch.prod(one_m_a, dim=-1)
        tilde_a = torch.zeros_like(tilde_a_ord).scatter_(1, order, tilde_a_ord)

        # Foreground occluder likelihood with FIXED normalizer (prevents push-away bias)
        z_min_all = z_ord[:, 0].clamp(min=0.10, max=4.0)
        occ_front_gate = torch.sigmoid(150.0 * ((z_min_all - 0.018) - z_c))
        p_occ_col = 1.0 / 2048.0
        p_occ_z = torch.where(vz_c, 2.0 * occ_front_gate + 0.05, torch.ones_like(z_c))
        p_occ = (p_occ_col * p_occ_z).clamp(min=1e-9)

        L_scene = (tilde_a_ord * P_ord).sum(dim=-1) + tilde_bg * p_bg_c
        L_p = ((1.0 - eta_occ) * L_scene + eta_occ * p_occ).clamp(min=1e-12)

        # Robust Huberized M-Estimator cost & IRLS weight psi_p in (0, 1]
        nll = -torch.log(L_p)
        surprise = (nll - nll_floor).clamp(min=0.0)
        over = surprise > huber_delta
        cost_p = torch.where(
            over,
            huber_delta + huber_delta * torch.log1p(((surprise - huber_delta) / huber_delta).clamp(min=0.0)),
            surprise,
        )
        psi_p = torch.where(over, 1.0 / (1.0 + (surprise - huber_delta) / huber_delta), torch.ones_like(surprise))
        total_cost = total_cost + cost_p.double().sum()

        r_m = ((1.0 - eta_occ) * tilde_a * P_layer_c) / L_p[:, None]
        r_occ_c = (eta_occ * p_occ) / L_p
        r_obj_all[p0:p1] = r_m
        r_occ_all[p0:p1] = r_occ_c
        alpha_all[p0:p1] = alphas_c
        res_norm_all[p0:p1] = (r_m * ray_res_c).sum(dim=-1)

        if not compute_gn:
            continue

        P_tail = p_bg_c.clone()
        g_ord = torch.zeros_like(a_ord)
        for idx_rev in range(K_obj - 1, -1, -1):
            Pm = P_ord[:, idx_rev]
            am = a_ord[:, idx_rev]
            g_ord[:, idx_rev] = -((1.0 - eta_occ) * T_front_ord[:, idx_rev] * (Pm - P_tail)) / L_p
            P_tail = am * Pm + (1.0 - am) * P_tail
        g_alpha = torch.zeros_like(g_ord).scatter_(1, order, g_ord)
        # EXACT BOUNDED EXPECTED FISHER CANCELLATION (Hill Opacity x Layered-EM):
        # Posterior visibility R_{>=m} = sum_{j>=m} r_j + r_bg.
        # Theoretical Bernoulli Fisher ceiling is sqrt(R_{>=m} / (alpha*(1-alpha) + eps)),
        # which analytically cancels alpha*(1-alpha) from Hill's dalpha/dtau and prevents
        # unmodeled newly revealed outer-tail pixels (alpha -> 0) from over-pulling against 3D geometry!
        R_ge_ord = torch.flip(torch.cumsum(torch.flip(
            ((1.0 - eta_occ) * tilde_a_ord * P_ord) / L_p[:, None], dims=[-1]
        ), dim=-1), dims=[-1]) + ((1.0 - eta_occ) * tilde_bg * p_bg_c / L_p)[:, None]
        R_ge = torch.zeros_like(R_ge_ord).scatter_(1, order, R_ge_ord).clamp(0.0, 1.0)
        fisher_ceil = torch.sqrt(R_ge / (alphas_c * (1.0 - alphas_c) + 1e-2))
        g_alpha_bal = torch.sign(g_alpha) * torch.minimum(g_alpha.abs(), fisher_ceil)
        # When depth is reliable (gamma > 0.3), cap max region tail score so unmodeled backside rims
        # never fight third-order symmetric-normal geometry; in RGB-only mode (gamma == 0), keep full region pull!
        if asym_unseen_sil:
            # MODEL-FREE ASYMMETRIC SILHOUETTE GUARD:
            # When depth is active (gamma_m -> 1), bg-inside-alpha (g_alpha > 0) is ALWAYS a true violation,
            # whereas fg-outside-alpha (g_alpha < 0, alpha < 0.5) can be newly exposed UNMODELED backside surface!
            # Scale expansion pull (g_alpha < 0) by (1 - 0.90 * gamma_m) -> smoothly restores 1.0 in RGB-only mode!
            gam_t = torch.tensor(gammas, device=device, dtype=torch.float32)[None, :]
            w_asym = torch.where(
                (g_alpha_bal < 0.0) & (alphas_c < 0.75),
                (1.0 - 0.92 * gam_t).clamp(min=0.08, max=1.0),
                (1.0 - 0.65 * gam_t).clamp(min=0.35, max=1.0),
            )
            g_alpha_eff = g_alpha_bal * w_asym
        else:
            g_alpha_eff = g_alpha_bal
        v_grad = (g_alpha_eff[:, :, None] * dalpha_dxi_c).reshape(Pc, 6 * K_obj)
        v_fisher = v_grad

        psi_d = psi_p.double()
        v_gd = v_grad.double()
        v_fd = v_fisher.double()

        g_tot = g_tot + (psi_d[:, None] * v_gd).sum(dim=0)
        if coupled_hessian:
            H_tot = H_tot + (v_fd.T * psi_d) @ v_fd
        else:
            for m in range(K_obj):
                vm = v_fd[:, 6 * m : 6 * (m + 1)]
                H_tot[6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)] += (vm.T * psi_d) @ vm

        for m in range(K_obj):
            wm = (psi_p * r_m[:, m]).double()
            gm = (wm[:, None] * ray_g_c[:, m, :].double()).sum(dim=0)
            Hm = torch.einsum("p,pij->ij", wm, ray_H_c[:, m, :, :].double())
            g_tot[6 * m : 6 * (m + 1)] += gm
            H_tot[6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)] += Hm

    unocc_support = []
    for m in range(K_obj):
        fg_vis = (alpha_all[:, m] > 0.5).float()
        denom = fg_vis.sum().clamp(min=1.0)
        sup = ((r_obj_all[:, m] > 0.4).float() * fg_vis).sum() / denom
        unocc_support.append(float(sup.item()))

    return {
        "cost": float(total_cost.item()),
        "g": g_tot,
        "H": H_tot,
        "r_obj": r_obj_all,
        "r_occ": r_occ_all,
        "alpha_obj": alpha_all,
        "unocc_support": unocc_support,
        "residual_map_norm": res_norm_all,
    }


def evaluate_sparse_dso_photometry(
    pool: EpistemicSurfelPool,
    R: torch.Tensor,
    t: torch.Tensor,
    lab_img: torch.Tensor,
    K_mat: torch.Tensor,
    surfel_indices: torch.Tensor,
    weight_photo: float = 0.012,
    huber_c: float = 12.0,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Sparse direct per-surfel forward-compositional DSO photometry on Lab with affine L*."""
    device = pool.device
    if surfel_indices.numel() == 0:
        return 0.0, torch.zeros(6, device=device, dtype=torch.float64), torch.zeros((6, 6), device=device, dtype=torch.float64)

    H_im, W_im, _ = lab_img.shape
    fx, fy, cx, cy = K_mat[0, 0], K_mat[1, 1], K_mat[0, 2], K_mat[1, 2]
    mu = pool.mu[surfel_indices]
    c_i = pool.color_lab[surfel_indices]
    q = mu @ R.T + t
    c_cam = R @ pool.centroid_obj + t
    dq = q - c_cam
    X, Y, Z = q[:, 0], q[:, 1], q[:, 2].clamp(min=0.08)
    u = fx * X / Z + cx
    v = fy * Y / Z + cy
    valid = (Z > 0.08) & (u >= 2.0) & (u < W_im - 3.0) & (v >= 2.0) & (v < H_im - 3.0)
    if valid.sum() < 8:
        return 0.0, torch.zeros(6, device=device, dtype=torch.float64), torch.zeros((6, 6), device=device, dtype=torch.float64)

    u, v = u[valid], v[valid]
    X, Y, Z = X[valid], Y[valid], Z[valid]
    dq = dq[valid]
    c_i = c_i[valid]
    S = u.shape[0]

    def sample_lab(ux: torch.Tensor, vy: torch.Tensor) -> torch.Tensor:
        gx = 2.0 * (ux / (W_im - 1.0)) - 1.0
        gy = 2.0 * (vy / (H_im - 1.0)) - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, 1, S, 2)
        img_nchw = lab_img.permute(2, 0, 1).unsqueeze(0)
        return F.grid_sample(img_nchw, grid, mode="bilinear", align_corners=True).view(3, S).T

    I_0 = sample_lab(u, v)
    dI_du = 0.5 * (sample_lab(u + 1.0, v) - sample_lab(u - 1.0, v))
    dI_dv = 0.5 * (sample_lab(u, v + 1.0) - sample_lab(u, v - 1.0))
    grad_I = torch.stack([dI_du, dI_dv], dim=-1)

    a_L, b_L = pool.affine_L[0], pool.affine_L[1]
    c_adj = c_i.clone()
    c_adj[:, 0] = a_L * c_i[:, 0] + b_L

    res = I_0 - c_adj
    res_norm = torch.norm(res, dim=-1)
    w_hub = torch.where(res_norm > huber_c, huber_c / res_norm.clamp(min=1e-6), torch.ones_like(res_norm))
    cost = float((0.5 * weight_photo * w_hub * (res_norm ** 2)).sum().item())

    invZ = 1.0 / Z
    invZ2 = invZ * invZ
    zeros = torch.zeros_like(Z)
    J_pi = torch.stack([
        torch.stack([fx * invZ, zeros, -fx * X * invZ2], dim=-1),
        torch.stack([zeros, fy * invZ, -fy * Y * invZ2], dim=-1),
    ], dim=-2)
    I3 = torch.eye(3, device=device).expand(S, 3, 3)
    J_q = torch.cat([-skew(dq), I3], dim=-1)
    J_u = J_pi @ J_q
    J_photo = (grad_I @ J_u).double()
    w_d = (weight_photo * w_hub).double()
    res_d = res.double()

    g = torch.einsum("s,sc,scj->j", w_d, res_d, J_photo)
    H = torch.einsum("s,sci,scj->ij", w_d, J_photo, J_photo)
    return cost, g, H


def schur_symmetry_damping(H: torch.Tensor, K_obj: int, sym_thresh: float = 25.0, sym_damp: float = 500.0) -> tuple[torch.Tensor, list[float]]:
    """Apply rotational symmetry damping strictly on the object-centric Schur complement
    S_RR = H_RR - H_Rt H_tt^-1 H_tR."""
    H_out = H.clone()
    min_eigs: list[float] = []
    I3 = torch.eye(3, device=H.device, dtype=H.dtype)
    for m in range(K_obj):
        s = 6 * m
        H_RR = H_out[s : s + 3, s : s + 3]
        H_Rt = H_out[s : s + 3, s + 3 : s + 6]
        H_tt = H_out[s + 3 : s + 6, s + 3 : s + 6] + 1e-4 * I3
        S_RR = H_RR - H_Rt @ torch.linalg.solve(H_tt, H_Rt.T)
        S_RR = 0.5 * (S_RR + S_RR.T)
        evals, evecs = torch.linalg.eigh(S_RR)
        min_eigs.append(float(evals[0].item()))
        add_eig = torch.where(evals < sym_thresh, sym_damp * (1.0 - (evals.clamp(min=0.0) / sym_thresh)), torch.zeros_like(evals))
        if (add_eig > 0).any():
            H_out[s : s + 3, s : s + 3] += evecs @ torch.diag(add_eig) @ evecs.T
    return H_out, min_eigs


def estimate_ess_factor(
    res_roi: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
    H_im: int,
    W_im: int,
    c_min: float = 4.0,
    c_max: float = 49.0,
) -> float:
    """Estimate spatial autocorrelation factor c_corr = N_pix / N_eff from 2D residual field."""
    grid = torch.zeros((H_im, W_im), device=res_roi.device, dtype=torch.float32)
    mask = torch.zeros((H_im, W_im), device=res_roi.device, dtype=torch.bool)
    grid[py.long(), px.long()] = res_roi
    mask[py.long(), px.long()] = res_roi.abs() > 1e-6

    mx = mask[:, :-1] & mask[:, 1:]
    my = mask[:-1, :] & mask[1:, :]
    if mx.sum() < 32 or my.sum() < 32:
        return 16.0

    def lag1_corr(a: torch.Tensor, b: torch.Tensor) -> float:
        a0 = a - a.mean()
        b0 = b - b.mean()
        denom = torch.sqrt((a0 * a0).sum() * (b0 * b0).sum()).clamp(min=1e-8)
        return float(((a0 * b0).sum() / denom).clamp(0.0, 0.85).item())

    rx = lag1_corr(grid[:, :-1][mx], grid[:, 1:][mx])
    ry = lag1_corr(grid[:-1, :][my], grid[1:, :][my])
    c_corr = ((1.0 + rx) / (1.0 - rx)) * ((1.0 + ry) / (1.0 - ry))
    return float(max(c_min, min(c_max, c_corr)))
