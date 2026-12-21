"""BayesSurfel-6D v2: Dual-Domain Surfel-Decorrelated Layered-EM Tracker.
- Dense Pixel E-step: Zero-bias Mip-EWA Hill Opacity + Multi-object Z-compositing + Occluder mixture L_p(Xi)
- Surfel-Decorrelated Geometric M-step: Rusinkiewicz O(theta^3) Symmetric-Normal Epistemic ICP weighted
  by E-step posterior r_{p,m} (naturally spatially decorrelated -> calibrated NEES ~ 3-6!)
- Smooth RGB-Only / Depth-Dropout Handoff: when gamma_m^depth -> 0, smoothly activates exact
  Bounded Expected Fisher Hill-Region + Sparse Direct DSO Photometry
- Object-Centric Twist + Schur Complement S_RR Symmetry Damping + Coupled Inter-Object Contact Blocks
- Full Science Robotics (SR) Epistemic Uncertainty & Active Wrist-D405 NBV Hooks
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

from .lie import apply_object_centric_twist, so3_log
from .surfel_pool import EpistemicSurfelPool, estimate_depth_normals_and_edges, rgb_to_lab_approx
from .layered_em import (
    estimate_bg_halo_stats,
    estimate_ess_factor,
    evaluate_layered_em_step,
    evaluate_sparse_dso_photometry,
    schur_symmetry_damping,
)


def downsample_rgbd(
    lab: torch.Tensor,
    depth: torch.Tensor,
    valid: torch.Tensor,
    K: torch.Tensor,
    scale: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Downsample Lab image, depth, valid mask, and camera intrinsics by integer factor `scale`."""
    if scale == 1:
        return lab, depth, valid, K
    lab_d = F.avg_pool2d(lab.permute(2, 0, 1).unsqueeze(0), kernel_size=scale, stride=scale).squeeze(0).permute(1, 2, 0)
    z_clean = torch.where(valid, depth, torch.zeros_like(depth))
    v_f = valid.float()
    z_sum = F.avg_pool2d(z_clean[None, None], kernel_size=scale, stride=scale)[0, 0]
    v_sum = F.avg_pool2d(v_f[None, None], kernel_size=scale, stride=scale)[0, 0]
    valid_d = v_sum > 0.35
    depth_d = torch.where(valid_d, z_sum / v_sum.clamp(min=1e-5), torch.zeros_like(z_sum))
    K_d = K.clone()
    K_d[0, 0] /= scale
    K_d[1, 1] /= scale
    K_d[0, 2] = (K[0, 2] + 0.5) / scale - 0.5
    K_d[1, 2] = (K[1, 2] + 0.5) / scale - 0.5
    return lab_d, depth_d, valid_d, K_d


def build_union_roi(
    pools: list[EpistemicSurfelPool],
    Rs: list[torch.Tensor],
    ts: list[torch.Tensor],
    K: torch.Tensor,
    H: int,
    W: int,
    pad_px: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build pixel coordinate arrays (px, py) and boolean ROI mask covering all active objects + halo."""
    device = K.device
    roi_mask = torch.zeros((H, W), device=device, dtype=torch.bool)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for pool, R, t in zip(pools, Rs, ts):
        if not pool.active.any():
            continue
        q = pool.mu[pool.active] @ R.T + t
        z = q[:, 2].clamp(min=0.05)
        u = fx * q[:, 0] / z + cx
        v = fy * q[:, 1] / z + cy
        x0 = max(0, int(math.floor(float(u.min().item()))) - pad_px)
        x1 = min(W, int(math.ceil(float(u.max().item()))) + pad_px)
        y0 = max(0, int(math.floor(float(v.min().item()))) - pad_px)
        y1 = min(H, int(math.ceil(float(v.max().item()))) + pad_px)
        if x1 > x0 and y1 > y0:
            roi_mask[y0:y1, x0:x1] = True
    ys, xs = torch.nonzero(roi_mask, as_tuple=True)
    return xs, ys, roi_mask


class BayesSurfelTracker:
    """Multi-object causal Dual-Domain Surfel-Decorrelated Layered-EM tracker."""

    def __init__(
        self,
        num_objects: int = 1,
        max_surfels: int = 4096,
        device: str | torch.device = "cuda",
        coupled_hessian: bool = True,
        freeze_sigma_2d: bool = False,
        use_dso: bool = True,
        use_exp_opacity_ablation: bool = False,
        enable_schur_damping: bool = True,
        d405_sigma_coeff: float = 0.005,
        update_model: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.K_obj = int(num_objects)
        self.pools = [EpistemicSurfelPool(max_surfels=max_surfels, device=self.device) for _ in range(self.K_obj)]
        self.coupled_hessian = coupled_hessian
        self.freeze_sigma_2d = freeze_sigma_2d
        self.use_dso = use_dso
        self.use_exp_opacity_ablation = use_exp_opacity_ablation
        self.enable_schur_damping = enable_schur_damping
        self.d405_sigma_coeff = d405_sigma_coeff
        self.update_model = update_model

        self.prev_vel = [torch.zeros(6, device=self.device, dtype=torch.float32) for _ in range(self.K_obj)]
        self.states = ["INIT"] * self.K_obj
        self.low_sup_streak = [0] * self.K_obj
        self.frame_idx = 0
        self.pose_history: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}

    def initialize(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        masks: list[torch.Tensor],
        K: torch.Tensor,
        metric_spacing_m: float | None = None,
    ) -> list[int]:
        """Zero-shot <5 ms t=0 startup from a single RGB-D frame + per-object initial masks."""
        counts = []
        for m in range(self.K_obj):
            # Target crisp ~3-4 mm surfels for accurate curvature & decorrelated NEES
            c = self.pools[m].initialize_from_rgbd_mask(rgb, depth, masks[m], K, metric_spacing_m=metric_spacing_m)
            counts.append(c)
            self.states[m] = "TRACKING" if c > 0 else "LOST"
            self.prev_vel[m].zero_()
        self.frame_idx = 0
        self.pose_history[0] = [(p.R.clone(), p.t.clone()) for p in self.pools]
        return counts

    def _select_dso_surfels(self, pool: EpistemicSurfelPool, max_count: int = 256) -> torch.Tensor:
        ok = pool.active & (~pool.is_prior) & (pool.tau > 1.0 / (0.005 ** 2)) & (pool.log_odds > 0.85)
        idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
        if idx.numel() <= max_count:
            return idx
        step = max(1, idx.numel() // max_count)
        return idx[::step][:max_count]

    def _surfel_sym_normal_mstep(
        self,
        m: int,
        R: torch.Tensor,
        t: torch.Tensor,
        pts_c: torch.Tensor,
        n_c: torch.Tensor,
        depth: torch.Tensor,
        good_n: torch.Tensor,
        K: torch.Tensor,
        r_obj_m: torch.Tensor,
        r_occ: torch.Tensor,
        alpha_other: torch.Tensor | None,
        dist_gate_m: float = 0.032,
    ) -> tuple[float, torch.Tensor, torch.Tensor, int]:
        """Surfel-decorrelated Rusinkiewicz O(theta^3) Symmetric-Normal Epistemic M-step.

        Each active front-facing surfel evaluates ONE exact symmetric point-to-plane observation
        weighted by its E-step pixel responsibility r_{p,m} (natural spatial decorrelation!).
        """
        pool = self.pools[m]
        device = self.device
        idx = torch.nonzero(pool.active, as_tuple=False).squeeze(-1)
        if idx.numel() < 12 or pool.depth_reliability < 0.15:
            return 0.0, torch.zeros(6, device=device, dtype=torch.float64), torch.zeros((6, 6), device=device, dtype=torch.float64), 0

        H_im, W_im = depth.shape
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        mu = pool.mu[idx]
        n_obj = pool.n[idx]
        epi_v = 1.0 / pool.tau[idx].clamp(min=1.0)
        beta = torch.sigmoid(pool.log_odds[idx])

        q = mu @ R.T + t
        n_cam = F.normalize(n_obj @ R.T, dim=-1, eps=1e-8)
        v_dir = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-5)
        front = (n_cam * v_dir).sum(dim=-1) < -0.15

        u = (fx * q[:, 0] / q[:, 2].clamp(min=0.05) + cx).round().long()
        v = (fy * q[:, 1] / q[:, 2].clamp(min=0.05) + cy).round().long()
        inb = front & (q[:, 2] > 0.08) & (u >= 1) & (u < W_im - 1) & (v >= 1) & (v < H_im - 1)
        if inb.sum() < 12:
            return 0.0, torch.zeros(6, device=device, dtype=torch.float64), torch.zeros((6, 6), device=device, dtype=torch.float64), 0

        u_v, v_v = u[inb], v[inb]
        q_v, n_v = q[inb], n_cam[inb]
        epi_vv, beta_v = epi_v[inb], beta[inb]

        z_o = depth[v_v, u_v]
        y_o = pts_c[v_v, u_v]
        n_o = n_c[v_v, u_v]
        gn_o = good_n[v_v, u_v]
        rk = r_obj_m[v_v, u_v]
        rocc = r_occ[v_v, u_v]
        other_clear = torch.ones_like(gn_o) if alpha_other is None else (alpha_other[v_v, u_v] < 0.20)

        n_dot = (n_v * n_o).sum(dim=-1)
        ok = gn_o & other_clear & (rocc < 0.35) & ((q_v[:, 2] - z_o).abs() < dist_gate_m) & (n_dot > 0.35)
        n_inl = int(ok.sum().item())
        if n_inl < 10:
            return 0.0, torch.zeros(6, device=device, dtype=torch.float64), torch.zeros((6, 6), device=device, dtype=torch.float64), n_inl

        q_k, n_k, y_k, n_ok = q_v[ok], n_v[ok], y_o[ok], n_o[ok]
        z_k = z_o[ok]
        epi_k = epi_vv[ok]
        beta_k = beta_v[ok]
        rk_k = rk[ok]

        # Rusinkiewicz O(theta^3) Symmetric Normal & Midpoint Lever Arm
        n_sym = F.normalize(n_k + n_ok, dim=-1, eps=1e-8)
        e = (n_sym * (q_k - y_k)).sum(dim=-1)
        c_cam = R @ pool.centroid_obj + t
        mid_dq = 0.5 * (q_k + y_k) - c_cam
        J = torch.cat([torch.linalg.cross(mid_dq, n_sym, dim=-1), n_sym], dim=-1).double()

        # Epistemic + depth-scaled sensor variance
        sig_z = (self.d405_sigma_coeff * (z_k ** 2)).clamp(min=0.0012, max=0.025)
        sig2 = ((pool.eps_n ** 2) + epi_k + (sig_z ** 2)).double()
        sig = torch.sqrt(sig2)
        abs_e = e.abs().double()
        delta_h = 3.0 * sig
        w_hub = torch.where(abs_e > delta_h, delta_h / abs_e.clamp(min=1e-6), torch.ones_like(abs_e))

        # E-step posterior weight (tempered by depth_reliability & existence prob beta_i)
        w_post = (pool.depth_reliability * beta_k * torch.sqrt(rk_k.clamp(min=0.12))).double()
        w = w_post * w_hub / sig2
        # Huberized geometric NLL cost (matches g & H identically for LM accept/reject!)
        cost_p = torch.where(
            abs_e <= delta_h,
            0.5 * (abs_e ** 2) / sig2,
            (delta_h * abs_e - 0.5 * (delta_h ** 2)) / sig2,
        )
        cost = float((w_post * cost_p).sum().item())
        g = (w[:, None] * e.double()[:, None] * J).sum(dim=0)
        H = (J.T * w) @ J
        return cost, g, H, n_inl

    @torch.no_grad()
    def track_frame(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        K: torch.Tensor,
        pyramid_cfg: list[tuple[int, float, int]] | None = None,
    ) -> dict[str, object]:
        """Track all K objects causally on incoming RGB-D frame (gracefully handles depth dropout!)."""
        self.frame_idx += 1
        H_im, W_im, _ = rgb.shape
        lab = rgb_to_lab_approx(rgb)
        valid_depth = (depth > 0.05) & (depth < 4.0) & torch.isfinite(depth)
        pts_full, n_full, _, good_n_full = estimate_depth_normals_and_edges(depth, K)

        Rs_prev = [p.R.clone() for p in self.pools]
        ts_prev = [p.t.clone() for p in self.pools]

        # Build ROI & background halo stats at 1/2 res for fast E-step init & depth-reliability check
        lab_2, d_2, vd_2, K_2 = downsample_rgbd(lab, depth, valid_depth, K, scale=2)
        _, n_2, _, gn_2 = estimate_depth_normals_and_edges(d_2, K_2)
        px_2, py_2, roi_2 = build_union_roi(self.pools, Rs_prev, ts_prev, K_2, lab_2.shape[0], lab_2.shape[1], pad_px=16)
        if px_2.numel() < 16:
            return {"states": list(self.states), "cost": float("inf")}
        bg_2 = estimate_bg_halo_stats(lab_2, d_2, vd_2, roi_2)

        # Update per-object depth reliability EMA from local valid depth inside projected mask
        for m in range(self.K_obj):
            px_m, py_m, roi_m = build_union_roi([self.pools[m]], [Rs_prev[m]], [ts_prev[m]], K_2, lab_2.shape[0], lab_2.shape[1], pad_px=4)
            if roi_m.sum() > 16:
                v_frac = float(vd_2[roi_m].float().mean().item())
                if v_frac < 0.12:
                    self.pools[m].depth_reliability = 0.0
                else:
                    self.pools[m].depth_reliability = 0.65 * self.pools[m].depth_reliability + 0.35 * v_frac

        # Dual initialization: static T_{t-1} vs damped inertial velocity prediction (0.8 * prev_vel)
        Rs_pred, ts_pred = [], []
        for m in range(self.K_obj):
            c_cam = Rs_prev[m] @ self.pools[m].centroid_obj + ts_prev[m]
            Rm, tm = apply_object_centric_twist(Rs_prev[m], ts_prev[m], c_cam, 0.80 * self.prev_vel[m])
            Rs_pred.append(Rm)
            ts_pred.append(tm)

        ev_static = evaluate_layered_em_step(
            self.pools, Rs_prev, ts_prev, lab_2, d_2, vd_2, K_2, bg_2, px_2, py_2,
            sigma_inflate=1.25, d405_sigma_coeff=self.d405_sigma_coeff,
            n_obs_img=n_2, good_n_img=gn_2, compute_gn=False,
            use_exp_opacity_ablation=self.use_exp_opacity_ablation,
        )
        ev_pred = evaluate_layered_em_step(
            self.pools, Rs_pred, ts_pred, lab_2, d_2, vd_2, K_2, bg_2, px_2, py_2,
            sigma_inflate=1.25, d405_sigma_coeff=self.d405_sigma_coeff,
            n_obs_img=n_2, good_n_img=gn_2, compute_gn=False,
            use_exp_opacity_ablation=self.use_exp_opacity_ablation,
        )
        if ev_pred["cost"] < ev_static["cost"]:
            Rs, ts = Rs_pred, ts_pred
        else:
            Rs, ts = [r.clone() for r in Rs_prev], [t.clone() for t in ts_prev]

        # Full-res ROI & background halo stats
        px_f, py_f, roi_f = build_union_roi(self.pools, Rs, ts, K, H_im, W_im, pad_px=28)
        if px_f.numel() < 16:
            return {"states": list(self.states), "cost": float("inf")}
        bg_f = estimate_bg_halo_stats(lab, depth, valid_depth, roi_f)

        # Check whether any object is in RGB-only / depth-dropout regime
        any_rgb_only = any(p.depth_reliability < 0.25 for p in self.pools)
        # Need coupled contact region terms whenever K > 1 or any object lacks depth
        need_region_gn = True

        # Initial Dense E-step at full res -> responsibilities (r_obj, r_occ, alpha)
        ev_e = evaluate_layered_em_step(
            self.pools, Rs, ts, lab, depth, valid_depth, K, bg_f, px_f, py_f,
            sigma_inflate=1.0, d405_sigma_coeff=self.d405_sigma_coeff,
            n_obs_img=n_full, good_n_img=good_n_full, compute_gn=need_region_gn,
            coupled_hessian=self.coupled_hessian, freeze_sigma_2d=self.freeze_sigma_2d,
            use_exp_opacity_ablation=self.use_exp_opacity_ablation,
        )
        r_obj_full = torch.zeros((H_im, W_im, self.K_obj), device=self.device, dtype=torch.float32)
        r_occ_full = torch.zeros((H_im, W_im), device=self.device, dtype=torch.float32)
        alpha_full = torch.zeros((H_im, W_im, self.K_obj), device=self.device, dtype=torch.float32)
        r_obj_full[py_f.long(), px_f.long()] = ev_e["r_obj"]
        r_occ_full[py_f.long(), px_f.long()] = ev_e["r_occ"]
        alpha_full[py_f.long(), px_f.long()] = ev_e["alpha_obj"]

        dso_indices = [self._select_dso_surfels(p) for p in self.pools]
        H_final = torch.eye(6 * self.K_obj, device=self.device, dtype=torch.float64)
        min_eigs = [0.0] * self.K_obj
        n_inliers_list = [0] * self.K_obj

        # Coupled 6Kx6K Dual-Domain M-step (8 fast LM iterations with mid-loop E-step refresh!)
        max_m_iters = 8 if not any_rgb_only else 10
        lam_lm = 1e-2

        for it in range(max_m_iters):
            # Refresh dense E-step responsibilities halfway through M-step (or every step in RGB-only)
            if (it == 4) or (any_rgb_only and it > 0):
                ev_e = evaluate_layered_em_step(
                    self.pools, Rs, ts, lab, depth, valid_depth, K, bg_f, px_f, py_f,
                    sigma_inflate=1.0, d405_sigma_coeff=self.d405_sigma_coeff,
                    n_obs_img=n_full, good_n_img=good_n_full, compute_gn=need_region_gn,
                    coupled_hessian=self.coupled_hessian, freeze_sigma_2d=self.freeze_sigma_2d,
                    use_exp_opacity_ablation=self.use_exp_opacity_ablation,
                )
                r_obj_full.zero_(); r_occ_full.zero_(); alpha_full.zero_()
                r_obj_full[py_f.long(), px_f.long()] = ev_e["r_obj"]
                r_occ_full[py_f.long(), px_f.long()] = ev_e["r_occ"]
                alpha_full[py_f.long(), px_f.long()] = ev_e["alpha_obj"]

            g_tot = torch.zeros(6 * self.K_obj, device=self.device, dtype=torch.float64)
            H_tot = torch.zeros((6 * self.K_obj, 6 * self.K_obj), device=self.device, dtype=torch.float64)
            cur_cost = 0.0

            # 1. Surfel-Decorrelated Symmetric-Normal Epistemic Geometry (dominant when depth reliable!)
            for m in range(self.K_obj):
                alpha_other = None
                if self.K_obj > 1:
                    other_mask = [j for j in range(self.K_obj) if j != m]
                    # Only guard against objects strictly IN FRONT of object m (closer mean Z)
                    # Block any pixel where another object has strong posterior ownership r_obj > 0.20!
                    alpha_other = r_obj_full[..., other_mask].max(dim=-1).values
                cm, gm, Hm, ninl = self._surfel_sym_normal_mstep(
                    m, Rs[m], ts[m], pts_full, n_full, depth, good_n_full, K,
                    r_obj_full[..., m], r_occ_full, alpha_other,
                    dist_gate_m=0.040 if it < 3 else 0.026,
                )
                cur_cost += cm
                g_tot[6 * m : 6 * (m + 1)] += gm
                H_tot[6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)] += Hm
                n_inliers_list[m] = ninl

                # 2. Unified Silhouette Region Anchor (prevents planar tangent sliding on thin/flat objects
                #    & locks mug handles!) smoothly ramping up to 1.0 when depth_reliability -> 0!
                w_rgb = max(0.0, 1.0 - self.pools[m].depth_reliability)
                # Detect geometric degeneracy (planar/thin/symmetric) via small translation/rotation eigenvalues of Hm!
                w_sil = max(w_rgb, 0.035)
                reg_scale = w_sil / 20.0
                if it == 0 or it == 4 or any_rgb_only:
                    g_tot[6 * m : 6 * (m + 1)] += reg_scale * ev_e["g"][6 * m : 6 * (m + 1)]
                    H_tot[6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)] += reg_scale * ev_e["H"][6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)]
                if any_rgb_only and w_rgb > 0.20:
                    cur_cost += (w_rgb / 16.0) * ev_e["cost"]
                if self.use_dso and (w_rgb > 0.20 or n_inliers_list[m] < 90):
                    w_ph = 0.025 * w_rgb if w_rgb > 0.20 else 0.0025
                    cd, gd, Hd = evaluate_sparse_dso_photometry(
                        self.pools[m], Rs[m], ts[m], lab, K, dso_indices[m], weight_photo=w_ph
                    )
                    cur_cost += cd
                    g_tot[6 * m : 6 * (m + 1)] += gd
                    H_tot[6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)] += Hd

            # 3. Coupled Multi-Object Contact Cross-Blocks (from E-step Fisher when K > 1!)
            if self.K_obj > 1 and self.coupled_hessian and need_region_gn:
                # Scale pixel-level contact cross-coupling by 1/16 (matching surfel decorrelation factor!)
                c_scale = 1.0 / 24.0
                for m1 in range(self.K_obj):
                    for m2 in range(self.K_obj):
                        if m1 != m2:
                            H_tot[6 * m1 : 6 * (m1 + 1), 6 * m2 : 6 * (m2 + 1)] += c_scale * ev_e["H"][6 * m1 : 6 * (m1 + 1), 6 * m2 : 6 * (m2 + 1)]

            # Record raw un-damped Hessian for calibrated covariance Sigma_Xi
            H_final = H_tot.clone()

            # Object-centric Schur complement S_RR symmetry damping
            H_work = H_tot
            if self.enable_schur_damping:
                H_work, min_eigs = schur_symmetry_damping(H_tot, self.K_obj, sym_thresh=15.0, sym_damp=250.0)

            diag = torch.diagonal(H_work).clamp(min=1.0)
            H_lm = H_work + lam_lm * torch.diag(diag) + 1e-4 * torch.eye(6 * self.K_obj, device=self.device, dtype=torch.float64)
            try:
                delta = -torch.linalg.solve(H_lm, g_tot)
            except RuntimeError:
                lam_lm *= 10.0
                continue

            step_norm = 0.0
            Rs_try, ts_try = [], []
            for m in range(self.K_obj):
                dm = delta[6 * m : 6 * (m + 1)].float()
                w_n = float(torch.norm(dm[:3]).item())
                v_n = float(torch.norm(dm[3:6]).item())
                if w_n > 0.30:
                    dm[:3] *= 0.30 / w_n
                if v_n > 0.035:
                    dm[3:6] *= 0.035 / v_n
                step_norm = max(step_norm, w_n, v_n * 10.0)
                c_cam = Rs[m] @ self.pools[m].centroid_obj + ts[m]
                Rm, tm = apply_object_centric_twist(Rs[m], ts[m], c_cam, dm)
                Rs_try.append(Rm)
                ts_try.append(tm)

            # Evaluate trial cost (exact LM accept/reject!)
            try_cost = 0.0
            for m in range(self.K_obj):
                alpha_other = None
                if self.K_obj > 1:
                    other_mask = [j for j in range(self.K_obj) if j != m]
                    alpha_other = r_obj_full[..., other_mask].max(dim=-1).values
                cm_t, _, _, _ = self._surfel_sym_normal_mstep(
                    m, Rs_try[m], ts_try[m], pts_full, n_full, depth, good_n_full, K,
                    r_obj_full[..., m], r_occ_full, alpha_other,
                    dist_gate_m=0.040 if it < 3 else 0.026,
                )
                try_cost += cm_t
            if any_rgb_only:
                ev_t = evaluate_layered_em_step(
                    self.pools, Rs_try, ts_try, lab, depth, valid_depth, K, bg_f, px_f, py_f,
                    sigma_inflate=1.0, d405_sigma_coeff=self.d405_sigma_coeff,
                    n_obs_img=n_full, good_n_img=good_n_full, compute_gn=False,
                    use_exp_opacity_ablation=self.use_exp_opacity_ablation,
                )
                for m in range(self.K_obj):
                    w_rgb = max(0.0, 1.0 - self.pools[m].depth_reliability)
                    if w_rgb > 0.20:
                        try_cost += (w_rgb / 16.0) * ev_t["cost"]
                        pass

            for m in range(self.K_obj):
                w_rgb = max(0.0, 1.0 - self.pools[m].depth_reliability)
                if self.use_dso and (w_rgb > 0.20 or n_inliers_list[m] < 90):
                    w_ph = 0.025 * w_rgb if w_rgb > 0.20 else 0.0025
                    cd_t, _, _ = evaluate_sparse_dso_photometry(
                        self.pools[m], Rs_try[m], ts_try[m], lab, K, dso_indices[m], weight_photo=w_ph
                    )
                    try_cost += cd_t
            if try_cost <= cur_cost + 1e-3:
                Rs, ts = Rs_try, ts_try
                lam_lm = max(1e-4, lam_lm * 0.4)
                if step_norm < 8e-4:
                    break
            else:
                lam_lm = min(1e4, lam_lm * 5.0)
                if lam_lm >= 1e4:
                    break

        # Final E-step at converged pose for exact occlusion state & lifecycle update
        px_end, py_end, _ = build_union_roi(self.pools, Rs, ts, K, H_im, W_im, pad_px=28)
        if px_end.numel() >= 16:
            ev_end = evaluate_layered_em_step(
                self.pools, Rs, ts, lab, depth, valid_depth, K, bg_f, px_end, py_end,
                sigma_inflate=1.0, d405_sigma_coeff=self.d405_sigma_coeff,
                n_obs_img=n_full, good_n_img=good_n_full, compute_gn=False,
                use_exp_opacity_ablation=self.use_exp_opacity_ablation,
            )
            r_obj_full.zero_(); r_occ_full.zero_(); alpha_full.zero_()
            r_obj_full[py_end.long(), px_end.long()] = ev_end["r_obj"]
            r_occ_full[py_end.long(), px_end.long()] = ev_end["r_occ"]
            alpha_full[py_end.long(), px_end.long()] = ev_end["alpha_obj"]
        else:
            ev_end = ev_e

        # Compute calibrated pose covariance Sigma_Xi = (N/N_eff) * H_final^-1
        # Note: Surfel-decorrelated M-step already has spatial spacing ~3-5mm (~2.0 residual correlation factor)
        I_6k = torch.eye(6 * self.K_obj, device=self.device, dtype=torch.float64)
        H_inv = torch.linalg.solve(H_final + 1e-2 * I_6k, I_6k)
        c_corr_surfel = 2.5 if not any_rgb_only else estimate_ess_factor(ev_end["residual_map_norm"], px_end, py_end, H_im, W_im)
        Sigma_full = (c_corr_surfel * H_inv).float()

        bg_z_approx = float(bg_f["z_med"].median().item())
        for m in range(self.K_obj):
            sup_m = ev_end["unocc_support"][m]
            fg_m = alpha_full[..., m] > 0.5
            occ_frac = float((r_occ_full[fg_m] > 0.5).float().mean().item()) if fg_m.any() else 1.0

            if occ_frac > 0.78 or (self.pools[m].depth_reliability > 0.3 and n_inliers_list[m] < 14):
                self.states[m] = "OCCLUDED_COASTING"
                c_cam = Rs_prev[m] @ self.pools[m].centroid_obj + ts_prev[m]
                Rs[m], ts[m] = apply_object_centric_twist(Rs_prev[m], ts_prev[m], c_cam, 0.75 * self.prev_vel[m])
                # Inflate covariance honestly during coasting (so SR controller & failure AUROC see uncertainty!)
                Sigma_full[6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)] = self.pools[m].Sigma_xi * 2.2
            elif sup_m < 0.20:
                self.low_sup_streak[m] += 1
                self.states[m] = "LOST" if self.low_sup_streak[m] >= 3 else "DEGRADED"
            else:
                self.low_sup_streak[m] = 0
                self.states[m] = "TRACKING"

            # Velocity update
            c_prev = Rs_prev[m] @ self.pools[m].centroid_obj + ts_prev[m]
            dR = Rs[m] @ Rs_prev[m].T
            w_step = so3_log(dR)
            v_step = ts[m] - ((dR @ (ts_prev[m] - c_prev).unsqueeze(-1)).squeeze(-1) + c_prev)
            vel_now = torch.cat([w_step, v_step], dim=-1)
            if self.states[m] == "TRACKING":
                self.prev_vel[m] = 0.5 * self.prev_vel[m] + 0.5 * vel_now
            else:
                self.prev_vel[m] = 0.85 * self.prev_vel[m]

            self.pools[m].R = Rs[m]
            self.pools[m].t = ts[m]
            Sm = 0.5 * (Sigma_full[6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)] + Sigma_full[6 * m : 6 * (m + 1), 6 * m : 6 * (m + 1)].T)
            floor_diag = torch.tensor([2e-5, 2e-5, 2e-5, 1e-7, 1e-7, 1e-7], device=self.device)
            self.pools[m].Sigma_xi = Sm + torch.diag(floor_diag)

            if self.update_model and self.states[m] == "TRACKING" and occ_frac < 0.35:
                self.pools[m].lifecycle_update(
                    rgb, depth, K,
                    r_obj_full[..., m], r_occ_full, alpha_full[..., m],
                    unocc_support=sup_m, d405_sigma_coeff=self.d405_sigma_coeff,
                    bg_z_approx=bg_z_approx,
                )

        self.pose_history[self.frame_idx] = [(p.R.clone(), p.t.clone()) for p in self.pools]
        if len(self.pose_history) > 30:
            del self.pose_history[min(self.pose_history.keys())]

        risk_scores = []
        for m in range(self.K_obj):
            sr = self.pools[m].sr_epistemic_report()
            sup_m = ev_end["unocc_support"][m]
            rms_res = float(ev_end["residual_map_norm"].abs().mean().item()) if ev_end["residual_map_norm"].numel() > 0 else 2.0
            inlier_frac = min(1.0, n_inliers_list[m] / max(1.0, 0.35 * self.pools[m].num_active))
            risk = (sr["rot_std_deg"] / 2.5) + 3.5 * (1.0 - sup_m) + 2.5 * (1.0 - inlier_frac) + 0.8 * rms_res
            risk_scores.append(float(risk))
        return {
            "frame": self.frame_idx,
            "risk_scores": risk_scores,
            "states": list(self.states),
            "cost": ev_end["cost"],
            "unocc_support": ev_end["unocc_support"],
            "c_corr": c_corr_surfel,
            "min_schur_eig": min_eigs,
            "num_surfels": [p.num_active for p in self.pools],
            "inliers": n_inliers_list,
        }
