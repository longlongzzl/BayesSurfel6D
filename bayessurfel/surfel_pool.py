"""Fixed-capacity epistemic 2D-surfel pool with metric-stride birth, normal-only Kalman fusion,
depth-scaled edge-safe carving, per-object buried-ghost decay, and SR epistemic NBV hooks."""
from __future__ import annotations
import math

import numpy as np
import torch
import torch.nn.functional as F


def build_tangent_basis(normals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct orthonormal tangent vectors (t1, t2) perpendicular to unit normals (..., 3)."""
    n = F.normalize(normals, dim=-1, eps=1e-8)
    # Pick non-parallel helper axis
    helper = torch.zeros_like(n)
    use_x = n[..., 2].abs() > 0.9
    helper[..., 0] = use_x.to(n.dtype)
    helper[..., 2] = (~use_x).to(n.dtype)
    t1 = F.normalize(torch.linalg.cross(helper, n, dim=-1), dim=-1, eps=1e-8)
    t2 = F.normalize(torch.linalg.cross(n, t1, dim=-1), dim=-1, eps=1e-8)
    return t1, t2


def estimate_depth_normals_and_edges(
    depth: torch.Tensor,
    K: torch.Tensor,
    fly_thresh_m: float = 0.015,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 3D points (H,W,3), camera-facing unit normals (H,W,3), valid mask, and non-edge mask.

    depth: (H, W) meters on GPU. K: (3, 3) intrinsics.
    """
    H, W = depth.shape
    device, dtype = depth.device, depth.dtype
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    lo_ok = (depth >= float(np.float32(min_depth_m))) if min_depth_m is not None else (depth > 0.05)
    hi_ok = (depth <= float(np.float32(max_depth_m))) if max_depth_m is not None else (depth < 4.0)
    valid = torch.isfinite(depth) & lo_ok & hi_ok
    # Sanitize invalid / NaN / Inf depths BEFORE any neighbor difference or bilateral sum (0.0 * NaN == NaN!)
    d_safe = torch.where(valid, depth, torch.zeros_like(depth))
    X = (xs - cx) * d_safe / fx
    Y = (ys - cy) * d_safe / fy
    pts = torch.stack([X, Y, d_safe], dim=-1)  # (H, W, 3)

    # Central differences with 1-px pad (require both neighbors valid so missing/NaN borders are flagged as edges!)
    dz_dx = torch.full_like(d_safe, 1e3)
    dz_dy = torch.full_like(d_safe, 1e3)
    vx_both = valid[:, 2:] & valid[:, :-2]
    vy_both = valid[2:, :] & valid[:-2, :]
    dz_dx[:, 1:-1] = torch.where(vx_both, (d_safe[:, 2:] - d_safe[:, :-2]).abs() * 0.5, dz_dx[:, 1:-1])
    dz_dy[1:-1, :] = torch.where(vy_both, (d_safe[2:, :] - d_safe[:-2, :]).abs() * 0.5, dz_dy[1:-1, :])
    max_grad = torch.maximum(dz_dx, dz_dy)
    # Depth-scaled flying pixel threshold
    scaled_fly = torch.clamp(fly_thresh_m * (d_safe / 0.5).clamp(min=0.5), min=0.008)
    non_edge = valid & (max_grad < scaled_fly)

    # Edge-preserving 3x3 depth smoothing before normal cross product (kills D405 finite-diff normal noise!)
    z_pad = F.pad(d_safe[None, None], (1, 1, 1, 1), mode="replicate")
    v_pad = F.pad(valid.float()[None, None], (1, 1, 1, 1), mode="replicate")
    z_acc = torch.zeros_like(d_safe)
    w_acc = torch.zeros_like(d_safe)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            zn = z_pad[0, 0, 1 + oy : 1 + oy + H, 1 + ox : 1 + ox + W]
            vn = v_pad[0, 0, 1 + oy : 1 + oy + H, 1 + ox : 1 + ox + W]
            w = vn * torch.exp(-((zn - d_safe) ** 2) / (2.0 * (0.008 ** 2)))
            z_acc += w * zn
            w_acc += w
    z_sm = torch.where(w_acc > 1e-4, z_acc / w_acc.clamp(min=1e-4), d_safe)
    pts_sm = torch.stack([(xs - cx) * z_sm / fx, (ys - cy) * z_sm / fy, z_sm], dim=-1)

    # Normal via cross product of smoothed neighbor vectors (pointing toward camera: n_z < 0)
    dx = torch.zeros_like(pts_sm)
    dy = torch.zeros_like(pts_sm)
    dx[:, 1:-1] = pts_sm[:, 2:] - pts_sm[:, :-2]
    dy[1:-1, :] = pts_sm[2:, :] - pts_sm[:-2, :]
    n = torch.linalg.cross(dy, dx, dim=-1)
    norm_len = torch.norm(n, dim=-1, keepdim=True)
    dx_len = torch.norm(dx, dim=-1)
    dy_len = torch.norm(dy, dim=-1)
    # P1-7: Scale-invariant relative degeneracy check (works cleanly at close range z=0.10..0.24m while strictly rejecting collinear/zero strips!)
    n_ok_raw = (
        torch.isfinite(n).all(dim=-1)
        & torch.isfinite(dx_len) & torch.isfinite(dy_len)
        & (dx_len > 1e-8) & (dy_len > 1e-8)
        & (norm_len.squeeze(-1) > 1e-3 * (dx_len * dy_len))
    )
    n = torch.where(n_ok_raw.unsqueeze(-1), n / norm_len.clamp(min=1e-12), torch.zeros_like(n))
    # Orient toward camera (ray points +Z, surface normal should point -Z / opposite ray)
    view_dir = F.normalize(pts, dim=-1, eps=1e-8)
    flip = (n * view_dir).sum(dim=-1, keepdim=True) > 0
    n = torch.where(flip, -n, n)
    good_n = non_edge & n_ok_raw & torch.isfinite(n).all(dim=-1) & ((n * n).sum(dim=-1) > 0.90)
    return pts, n, valid, good_n


def rgb_to_lab_approx(rgb: torch.Tensor) -> torch.Tensor:
    """Fast GPU RGB [0,1] -> CIE Lab-like perceptual space (L in [0,100], a,b in [-100,100])."""
    rgb_c = rgb.clamp(0.0, 1.0)
    # sRGB linearize approx
    lin = torch.where(rgb_c <= 0.04045, rgb_c / 12.92, ((rgb_c + 0.055) / 1.055) ** 2.4)
    # RGB -> XYZ (D65)
    M = torch.tensor(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        device=rgb.device,
        dtype=rgb.dtype,
    )
    xyz = lin @ M.T
    ref = torch.tensor([0.95047, 1.00000, 1.08883], device=rgb.device, dtype=rgb.dtype)
    t = xyz / ref
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = torch.where(t > eps, t.clamp(min=1e-8) ** (1.0 / 3.0), (kappa * t + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], dim=-1)


def build_init_geometry_plan(
    depth: torch.Tensor,
    mask_clean: torch.Tensor,
    K: torch.Tensor,
    max_surfels: int,
    metric_spacing_m: float | None = None,
    pts_normals_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ry0: int = 0,
    rx0: int = 0,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
) -> dict:
    """Authoritative device-side initialization geometry & stride plan shared by preflight and surfel spawning.

    Executes strictly on `depth.device` (CUDA when tracker is on CUDA) using the exact same backprojection,
    quantile diameter, metric stride, normal-validity check, <12 fallback, and deterministic M <= N//2 selection.
    """
    H_r, W_r = int(mask_clean.shape[0]), int(mask_clean.shape[1])
    if pts_normals_cache is not None:
        pts_f, nrm_f, val_f, gn_f = pts_normals_cache
        pts = pts_f[ry0 : ry0 + H_r, rx0 : rx0 + W_r]
        normals = nrm_f[ry0 : ry0 + H_r, rx0 : rx0 + W_r]
        valid = val_f[ry0 : ry0 + H_r, rx0 : rx0 + W_r]
        good_n = gn_f[ry0 : ry0 + H_r, rx0 : rx0 + W_r]
        dep_r = depth[ry0 : ry0 + H_r, rx0 : rx0 + W_r] if depth.shape != mask_clean.shape else depth
    else:
        dep_r = depth[ry0 : ry0 + H_r, rx0 : rx0 + W_r] if depth.shape != mask_clean.shape else depth
        if ry0 == 0 and rx0 == 0:
            pts, normals, valid, good_n = estimate_depth_normals_and_edges(dep_r, K, min_depth_m=min_depth_m, max_depth_m=max_depth_m)
        else:
            K_roi = K.clone()
            K_roi[0, 2] = K[0, 2] - float(rx0)
            K_roi[1, 2] = K[1, 2] - float(ry0)
            pts, normals, valid, good_n = estimate_depth_normals_and_edges(dep_r, K_roi, min_depth_m=min_depth_m, max_depth_m=max_depth_m)

    fg_valid = mask_clean & valid
    n_fg = int(fg_valid.sum().item())
    if n_fg < 16:
        return {"feasible": False, "M": 0, "stride": 2, "s_metric": 0.005, "ry0": int(ry0), "rx0": int(rx0)}

    fg_pts = pts[fg_valid]
    z_med = float(dep_r[fg_valid].median().item())
    p_lo = torch.quantile(fg_pts, 0.05, dim=0)
    p_hi = torch.quantile(fg_pts, 0.95, dim=0)
    diam = float(torch.norm(p_hi - p_lo).item())
    if metric_spacing_m is not None:
        s_metric = float(metric_spacing_m)
    else:
        s_metric = max(0.0028, min(0.010, math.sqrt(math.pi * (diam ** 2) / 2800.0)))

    centroid = torch.sort(fg_pts, dim=0, stable=True).values[(fg_pts.shape[0] - 1) // 2]
    fx = float(K[0, 0].item())
    z_floor_s = min(0.1, float(min_depth_m)) if min_depth_m is not None else 0.1
    stride = max(2, int(round(s_metric * fx / max(z_med, z_floor_s))))
    oy = ((stride // 2) - int(ry0)) % stride
    ox = ((stride // 2) - int(rx0)) % stride
    grid = torch.zeros((H_r, W_r), device=mask_clean.device, dtype=torch.bool)
    grid[oy::stride, ox::stride] = True
    # B7: Strictly require finite, nondegenerate unit normals & finite 3D points (NEVER drop good_n to admit 0/NaN normals!)
    valid_n = (
        good_n
        & torch.isfinite(pts).all(dim=-1)
        & torch.isfinite(normals).all(dim=-1)
        & ((normals * normals).sum(dim=-1) > 0.90)
    )
    spawn_mask = grid & mask_clean & valid_n
    if int(spawn_mask.sum().item()) < 12 and stride > 2:
        # Retry stride-2 grid ONLY within pixels that still have certified finite unit normals,
        # AND update `stride = 2` so reported sampling stride & projected surfel area match actual spacing!
        grid2 = torch.zeros((H_r, W_r), device=mask_clean.device, dtype=torch.bool)
        grid2[(1 - int(ry0)) % 2 :: 2, (1 - int(rx0)) % 2 :: 2] = True
        spawn_mask = grid2 & mask_clean & valid_n
        stride = 2

    sp_pts = pts[spawn_mask]
    sp_n = normals[spawn_mask]
    n_sp = int(sp_pts.shape[0])
    M = min(n_sp, int(max_surfels) // 2)
    sel_idx = None
    if n_sp > M and M > 0:
        # Deterministic uniform selection (identical across preflight & initialization!)
        sel_idx = torch.linspace(0, n_sp - 1, M, device=mask_clean.device).round().long().clamp(0, n_sp - 1)
        sp_pts = sp_pts[sel_idx]
        sp_n = sp_n[sel_idx]

    ok = (
        (M >= 12)
        and bool(torch.isfinite(centroid).all().item())
        and bool(torch.isfinite(sp_pts).all().item())
        and bool(torch.isfinite(sp_n).all().item())
        and bool(((sp_n * sp_n).sum(dim=-1) > 0.90).all().item())
    )
    return {
        "feasible": ok,
        "M": int(M),
        "s_metric": float(s_metric),
        "stride": int(stride),
        "fx": float(fx),
        "centroid": centroid.clone(),
        "sp_pts": sp_pts,
        "sp_n": sp_n,
        "spawn_mask": spawn_mask,
        "sel_idx": sel_idx,
        "mask_clean": mask_clean,
        "ry0": int(ry0),
        "rx0": int(rx0),
    }


class EpistemicSurfelPool:
    """Fixed-capacity SoA epistemic 2D-surfel pool for one rigid object (CUDA-Graph safe)."""

    def __init__(
        self,
        max_surfels: int = 4096,
        metric_spacing_m: float = 0.005,
        feat_dim: int = 16,
        device: str | torch.device = "cuda",
    ) -> None:
        self.N = int(max_surfels)
        self.s_metric = float(metric_spacing_m)
        self.feat_dim = int(feat_dim)
        self.device = torch.device(device)

        # Canonical object-frame attributes
        self.mu = torch.zeros((self.N, 3), device=self.device, dtype=torch.float32)
        self.n = torch.zeros((self.N, 3), device=self.device, dtype=torch.float32)
        self.n[:, 2] = -1.0
        self.t1 = torch.zeros((self.N, 3), device=self.device, dtype=torch.float32)
        self.t1[:, 0] = 1.0
        self.t2 = torch.zeros((self.N, 3), device=self.device, dtype=torch.float32)
        self.t2[:, 1] = 1.0
        self.scale = torch.full((self.N, 2), 0.65 * self.s_metric, device=self.device, dtype=torch.float32)
        self.area = torch.full((self.N,), self.s_metric ** 2, device=self.device, dtype=torch.float32)
        self.eps_n = 0.0012  # 1.2 mm normal thickness
        self.color_lab = torch.zeros((self.N, 3), device=self.device, dtype=torch.float32)
        self.feat = torch.zeros((self.N, self.feat_dim), device=self.device, dtype=torch.float32)
        self.feat_valid = torch.zeros((self.N,), device=self.device, dtype=torch.bool)
        self.dino_feat = torch.zeros((self.N, 384), device=self.device, dtype=torch.float16)
        self.dino_valid = torch.zeros((self.N,), device=self.device, dtype=torch.bool)
        # Epistemic precision tau_i = 1 / sigma_epi^2 (m^-2)
        self.tau = torch.full((self.N,), 1.0 / (0.025 ** 2), device=self.device, dtype=torch.float32)
        # Existence log-odds l_i (beta_i = sigmoid(l_i))
        self.log_odds = torch.full((self.N,), -4.0, device=self.device, dtype=torch.float32)
        self.active = torch.zeros((self.N,), device=self.device, dtype=torch.bool)
        self.is_prior = torch.zeros((self.N,), device=self.device, dtype=torch.bool)
        self.ghost_strikes = torch.zeros((self.N,), device=self.device, dtype=torch.int32)
        self.hits = torch.zeros((self.N,), device=self.device, dtype=torch.int32)

        # Object pose T_cam_obj = (R, t) and calibrated 6x6 object-centric pose covariance
        self.R = torch.eye(3, device=self.device, dtype=torch.float32)
        self.t = torch.zeros(3, device=self.device, dtype=torch.float32)
        self.Sigma_xi = torch.diag(torch.tensor([1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-5], device=self.device))
        self.depth_reliability = 1.0  # gamma_k^depth EMA in [0, 1]
        self.affine_L = torch.tensor([1.0, 0.0], device=self.device, dtype=torch.float32)

        # Appearance histogram H_k^global: 16x16x8 Lab histogram (L:8, a:16, b:16)
        self.hist = torch.full((8, 16, 16), 1e-3, device=self.device, dtype=torch.float32)
        self.hist /= self.hist.sum()

        # Observed viewing directions on unit sphere (for SR NBV coverage)
        self.observed_dirs: list[torch.Tensor] = []

    @property
    def num_active(self) -> int:
        return int(self.active.sum().item())

    @property
    def centroid_obj(self) -> torch.Tensor:
        if not self.active.any():
            return torch.zeros(3, device=self.device, dtype=torch.float32)
        w = torch.sigmoid(self.log_odds[self.active])
        return (self.mu[self.active] * w.unsqueeze(-1)).sum(dim=0) / w.sum().clamp(min=1e-6)

    @property
    def centroid_cam(self) -> torch.Tensor:
        return self.R @ self.centroid_obj + self.t

    def active_surface_covariances_obj(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute Sigma_i^surf = s1^2 t1 t1^T + s2^2 t2 t2^T + eps_n^2 n n^T for active indices."""
        t1 = self.t1[idx]
        t2 = self.t2[idx]
        n = self.n[idx]
        s1 = self.scale[idx, 0]
        s2 = self.scale[idx, 1]
        S = (
            (s1 * s1)[:, None, None] * (t1[:, :, None] * t1[:, None, :])
            + (s2 * s2)[:, None, None] * (t2[:, :, None] * t2[:, None, :])
            + (self.eps_n ** 2) * (n[:, :, None] * n[:, None, :])
        )
        return S

    def update_histogram(self, lab_pixels: torch.Tensor, weights: torch.Tensor | None = None, ema: float = 0.15) -> None:
        """Update compact 8x16x16 Lab appearance histogram via EMA."""
        if lab_pixels.numel() == 0:
            return
        L_bin = ((lab_pixels[:, 0].clamp(0.0, 99.9) / 100.0) * 8.0).long().clamp(0, 7)
        a_bin = (((lab_pixels[:, 1].clamp(-100.0, 99.9) + 100.0) / 200.0) * 16.0).long().clamp(0, 15)
        b_bin = (((lab_pixels[:, 2].clamp(-100.0, 99.9) + 100.0) / 200.0) * 16.0).long().clamp(0, 15)
        flat = L_bin * 256 + a_bin * 16 + b_bin
        w = torch.ones_like(flat, dtype=torch.float32) if weights is None else weights.float()
        h = torch.zeros(8 * 16 * 16, device=self.device, dtype=torch.float32)
        h.scatter_add_(0, flat, w)
        h = h.view(8, 16, 16) + 0.05  # Laplace smoothing
        h = h / h.sum().clamp(min=1e-6)
        self.hist = (1.0 - ema) * self.hist + ema * h
        self.hist = self.hist / self.hist.sum().clamp(min=1e-6)

    def lookup_histogram_prob(self, lab_img: torch.Tensor) -> torch.Tensor:
        """Evaluate global Lab color likelihood P(I_p) across (H, W, 3) or (M, 3) Lab pixels."""
        L_bin = ((lab_img[..., 0].clamp(0.0, 99.9) / 100.0) * 8.0).long().clamp(0, 7)
        a_bin = (((lab_img[..., 1].clamp(-100.0, 99.9) + 100.0) / 200.0) * 16.0).long().clamp(0, 15)
        b_bin = (((lab_img[..., 2].clamp(-100.0, 99.9) + 100.0) / 200.0) * 16.0).long().clamp(0, 15)
        return self.hist[L_bin, a_bin, b_bin]

    def initialize_from_rgbd_mask(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        mask: torch.Tensor,
        K: torch.Tensor,
        metric_spacing_m: float | None = None,
        geom_plan: dict | None = None,
        min_depth_m: float | None = None,
        max_depth_m: float | None = None,
    ) -> int:
        """Zero-shot <5 ms t=0 initialization from a single RGB-D frame + mask.

        Sets initial object frame centered at median 3D mask centroid with R = I_3.
        When `geom_plan` is provided (from `build_init_geometry_plan`), consumes the exact preflight
        device-side geometry plan so preflight and spawning agree bit-for-bit.
        """
        lab = rgb_to_lab_approx(rgb)
        if geom_plan is None:
            geom_plan = build_init_geometry_plan(depth, mask, K, self.N, metric_spacing_m=metric_spacing_m, min_depth_m=min_depth_m, max_depth_m=max_depth_m)
        if (not geom_plan.get("feasible", False)) or int(geom_plan.get("M", 0)) < 12:
            return 0

        self.s_metric = float(geom_plan["s_metric"])
        self.R = torch.eye(3, device=self.device, dtype=torch.float32)
        self.t = geom_plan["centroid"].to(device=self.device, dtype=torch.float32).clone()

        ry0 = int(geom_plan.get("ry0", 0))
        rx0 = int(geom_plan.get("rx0", 0))
        m_clean = geom_plan["mask_clean"]
        H_r, W_r = int(m_clean.shape[0]), int(m_clean.shape[1])
        lab_r = lab[ry0 : ry0 + H_r, rx0 : rx0 + W_r]
        self.update_histogram(lab_r[m_clean], ema=1.0)

        fx = float(geom_plan.get("fx", float(K[0, 0].item())))
        stride = int(geom_plan["stride"])
        spawn_mask = geom_plan["spawn_mask"]
        sp_pts = geom_plan["sp_pts"].to(device=self.device, dtype=torch.float32)
        sp_n = geom_plan["sp_n"].to(device=self.device, dtype=torch.float32)
        sp_lab = lab_r[spawn_mask]
        sel_idx = geom_plan.get("sel_idx")
        if sel_idx is not None:
            sp_lab = sp_lab[sel_idx]
        M = int(geom_plan["M"])
        if (not geom_plan.get("feasible", False)) or M < 12:
            return 0
        if (not bool(torch.isfinite(sp_pts).all().item())) or (not bool(torch.isfinite(sp_n).all().item())) or (not bool(((sp_n * sp_n).sum(dim=-1) > 0.90).all().item())):
            return 0

        mu_obj = (sp_pts - self.t) @ self.R
        n_obj_raw = sp_n @ self.R
        n_obj_len = torch.norm(n_obj_raw, dim=-1, keepdim=True)
        if not bool((torch.isfinite(n_obj_raw).all(dim=-1) & (n_obj_len.squeeze(-1) > 0.90)).all().item()):
            return 0
        n_obj = n_obj_raw / n_obj_len.clamp(min=1e-8)
        t1, t2 = build_tangent_basis(n_obj)
        # Exact 3D surface area accounting for perspective depth Z_i and foreshortening 1/|n.v|!
        sp_z = sp_pts[:, 2].clamp(min=(min(0.08, float(min_depth_m)) if min_depth_m is not None else 0.08))
        sp_v = F.normalize(sp_pts, dim=-1, eps=1e-8)
        cos_fore = (sp_n * sp_v).sum(dim=-1).abs().clamp(min=0.28)
        eff_s_i = (stride * sp_z / fx)
        eff_area_i = (eff_s_i ** 2) / cos_fore
        eff_rad_i = (0.65 * eff_s_i).clamp(max=1.15 * self.s_metric)
        if (not bool(torch.isfinite(mu_obj).all().item())) or (not bool(torch.isfinite(eff_area_i).all().item())) or (not bool(torch.isfinite(eff_rad_i).all().item())):
            return 0

        self.mu[:M] = mu_obj
        self.n[:M] = n_obj
        self.t1[:M] = t1
        self.t2[:M] = t2
        self.scale[:M] = eff_rad_i.unsqueeze(-1).expand(M, 2)
        self.area[:M] = eff_area_i
        self.color_lab[:M] = sp_lab
        # Initial observed metric precision: ~ (4 mm)^-2
        self.tau[:M] = 1.0 / (0.002 ** 2)
        self.log_odds[:M] = 2.0
        self.active[:M] = True
        self.is_prior[:M] = False
        self.hits[:M] = 1
        self.observed_dirs = [F.normalize(-self.t @ self.R, dim=0)]
        return M

    def inject_prior_surfels(
        self,
        pts_obj: torch.Tensor,
        normals_obj: torch.Tensor,
        colors_lab: torch.Tensor,
        sigma_epi_m: float = 0.025,
    ) -> int:
        """Inject asynchronous single-view 3D generator backside surfels with high epistemic variance."""
        free_idx = torch.nonzero(~self.active, as_tuple=False).squeeze(-1)
        if free_idx.numel() == 0 or pts_obj.shape[0] == 0:
            return 0
        # Filter out prior points already covered within 1.5 * s_metric by active real surfels
        if self.active.any():
            act_mu = self.mu[self.active]
            dmin = torch.cdist(pts_obj, act_mu).min(dim=-1).values
            keep = dmin > 1.5 * self.s_metric
            pts_obj = pts_obj[keep]
            normals_obj = normals_obj[keep]
            colors_lab = colors_lab[keep]
        K_add = min(pts_obj.shape[0], free_idx.numel())
        if K_add == 0:
            return 0
        if pts_obj.shape[0] > K_add:
            perm = torch.randperm(pts_obj.shape[0], device=self.device)[:K_add]
            pts_obj, normals_obj, colors_lab = pts_obj[perm], normals_obj[perm], colors_lab[perm]
        slots = free_idx[:K_add]
        n_obj = F.normalize(normals_obj, dim=-1, eps=1e-8)
        t1, t2 = build_tangent_basis(n_obj)
        self.mu[slots] = pts_obj
        self.n[slots] = n_obj
        self.t1[slots] = t1
        self.t2[slots] = t2
        self.scale[slots] = 0.70 * self.s_metric
        self.area[slots] = self.s_metric ** 2
        self.color_lab[slots] = colors_lab
        self.tau[slots] = 1.0 / (sigma_epi_m ** 2)
        self.log_odds[slots] = 0.5  # moderate initial existence probability (~0.62)
        self.active[slots] = True
        self.is_prior[slots] = True
        self.ghost_strikes[slots] = 0
        self.hits[slots] = 0
        return K_add

    @torch.no_grad()
    def lifecycle_update(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        K: torch.Tensor,
        r_obj: torch.Tensor,
        r_occ: torch.Tensor,
        alpha_obj: torch.Tensor,
        unocc_support: float,
        max_new_per_frame: int = 96,
        d405_sigma_coeff: float = 0.008,
        bg_z_approx: float = 0.78,
    ) -> dict[str, int]:
        """Online surfel lifecycle:
        1. Normal-only pose-Sigma_xi Kalman hit update + forgetting factor.
        2. Depth-scaled edge-safe free-space ray carving (only strictly behind surfel).
        3. Per-object front-facing buried-ghost prior decay (safe against back walls & stacked lids).
        4. Metric-stride fixed-slot birth + co-planar merging.
        """
        stats = {"updated": 0, "carved": 0, "ghost_decayed": 0, "spawned": 0, "merged": 0}
        if not self.active.any():
            return stats

        H, W = depth.shape
        lab = rgb_to_lab_approx(rgb)
        pts_cam, n_obs, valid, good_n = estimate_depth_normals_and_edges(depth, K)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        # Record observed viewing direction in canonical frame
        v_cam_obj = F.normalize(-self.t @ self.R, dim=0)
        if not self.observed_dirs or max(float((v_cam_obj * d).sum()) for d in self.observed_dirs) < 0.96:
            self.observed_dirs.append(v_cam_obj.clone())

        # Project active surfels into current image
        idx = torch.nonzero(self.active, as_tuple=False).squeeze(-1)
        q = self.mu[idx] @ self.R.T + self.t  # (M, 3)
        n_cam = F.normalize(self.n[idx] @ self.R.T, dim=-1, eps=1e-8)
        z_i = q[:, 2]
        u_i = fx * q[:, 0] / z_i.clamp(min=0.05) + cx
        v_i = fy * q[:, 1] / z_i.clamp(min=0.05) + cy
        ui = u_i.round().long()
        vi = v_i.round().long()
        in_view = (z_i > 0.08) & (ui >= 1) & (ui < W - 1) & (vi >= 1) & (vi < H - 1)
        if not in_view.any():
            return stats

        iv = torch.nonzero(in_view, as_tuple=False).squeeze(-1)
        s_idx = idx[iv]
        q_v = q[iv]
        n_cam_v = n_cam[iv]
        z_v = z_i[iv]
        u_px = ui[iv]
        v_px = vi[iv]

        # Sample pixel observations at projected centers
        z_p = depth[v_px, u_px]
        p_obs = pts_cam[v_px, u_px]
        n_p = n_obs[v_px, u_px]
        lab_p = lab[v_px, u_px]
        r_k_p = r_obj[v_px, u_px]
        r_occ_p = r_occ[v_px, u_px]
        a_k_p = alpha_obj[v_px, u_px]
        ok_p = good_n[v_px, u_px]

        # View vector from camera to surfel (unit)
        view_vec = F.normalize(q_v, dim=-1, eps=1e-8)
        front_facing = (n_cam_v * view_vec).sum(dim=-1) < -0.25

        # Pose-propagated normal variance per surfel: sigma_pose_n^2 = n^T J_q Sigma_xi J_q^T n
        c_cam = self.centroid_cam
        dq = q_v - c_cam  # (Mv, 3)
        # n^T [-[dq]_x | I] = [ (n x dq)^T | n^T ] = [ -(dq x n)^T | n^T ]
        n_cross_dq = torch.linalg.cross(dq, n_cam_v, dim=-1)  # note: n^T(-[dq]_x) = (dq x n)^T
        g_pose = torch.cat([n_cross_dq, n_cam_v], dim=-1)  # (Mv, 6)
        var_pose_n = ((g_pose @ self.Sigma_xi) * g_pose).sum(dim=-1).clamp(min=1e-8)

        # Depth-scaled sensor noise sigma_z(Z) ~ coeff * Z^2
        sigma_z_p = (d405_sigma_coeff * (z_p ** 2)).clamp(min=0.0015, max=0.03)
        tau_carve = torch.maximum(
            torch.full_like(z_p, 0.012),
            3.0 * torch.sqrt(sigma_z_p ** 2 + var_pose_n),
        )

        # --- 1. Normal-only Pose-Sigma_xi Kalman Hit Fusion ---
        # Signed distance along surfel normal
        signed_d = ((p_obs - q_v) * n_cam_v).sum(dim=-1)
        normal_agree = (n_cam_v * n_p).sum(dim=-1) > 0.45
        hit_mask = ok_p & front_facing & (r_k_p > 0.65) & (r_occ_p < 0.15) & normal_agree & (signed_d.abs() < 2.0 * tau_carve)
        if hit_mask.any():
            h_slots = s_idx[hit_mask]
            # Forgetting factor to prevent infinite rigidity
            q_forget = 1e-6
            tau_old = self.tau[h_slots] / (1.0 + q_forget * self.tau[h_slots])
            var_obs = (sigma_z_p[hit_mask] ** 2) + var_pose_n[hit_mask]
            tau_b = 1.0 / var_obs.clamp(min=1e-7)
            K_gain = tau_b / (tau_old + tau_b)
            # Normal-only position update in canonical frame (zero tangential sliding!)
            delta_n = (K_gain * signed_d[hit_mask]).unsqueeze(-1) * self.n[h_slots]
            self.mu[h_slots] = self.mu[h_slots] + delta_n
            # Smooth normal update in canonical frame
            n_obs_obj = F.normalize(n_p[hit_mask] @ self.R, dim=-1, eps=1e-8)
            n_new = F.normalize((1.0 - 0.25 * K_gain).unsqueeze(-1) * self.n[h_slots] + (0.25 * K_gain).unsqueeze(-1) * n_obs_obj, dim=-1, eps=1e-8)
            self.n[h_slots] = n_new
            t1_n, t2_n = build_tangent_basis(n_new)
            self.t1[h_slots], self.t2[h_slots] = t1_n, t2_n
            # Color EMA update
            self.color_lab[h_slots] = 0.85 * self.color_lab[h_slots] + 0.15 * lab_p[hit_mask]
            # Precision update capped by pose-tied epistemic floor
            tau_floor_cap = 1.0 / (var_pose_n[hit_mask] + (0.0015 ** 2))
            self.tau[h_slots] = torch.minimum(tau_old + tau_b, tau_floor_cap)
            self.log_odds[h_slots] = (self.log_odds[h_slots] + 0.6).clamp(max=5.0)
            self.is_prior[h_slots] = False
            self.ghost_strikes[h_slots] = 0
            self.hits[h_slots] += 1
            stats["updated"] = int(hit_mask.sum().item())

        # --- 2. Depth-Scaled Edge-Safe Free-Space Ray Carving ---
        if unocc_support > 0.65 and self.depth_reliability > 0.5:
            # NEVER carve inside silhouette band alpha in (0.05, 0.95) or on flying edges!
            safe_interior = (a_k_p <= 0.05) | (a_k_p >= 0.95)
            carve_mask = ok_p & front_facing & safe_interior & (r_occ_p < 0.10) & (z_p > z_v + tau_carve)
            if carve_mask.any():
                c_slots = s_idx[carve_mask]
                self.log_odds[c_slots] -= 1.2
                dead = self.log_odds[c_slots] < -1.5
                if dead.any():
                    self.active[c_slots[dead]] = False
                    stats["carved"] = int(dead.sum().item())

        # --- 3. Per-Object Front-Facing Buried-Ghost Prior Decay ---
        # Strictly requires SAME object ownership (r_k > 0.8), front-facing surfel,
        # front normal alignment (so back walls are NEVER deleted!), and buried behind observed front shell.
        ghost_cand = (
            self.is_prior[s_idx]
            & ok_p
            & (r_k_p > 0.80)
            & front_facing
            & ((n_cam_v * n_p).sum(dim=-1) > 0.50)
            & (z_v > z_p + tau_carve)
        )
        if ghost_cand.any():
            g_slots = s_idx[ghost_cand]
            self.ghost_strikes[g_slots] += 1
            self.log_odds[g_slots] -= 0.8
            dead_g = (self.ghost_strikes[g_slots] >= 3) | (self.log_odds[g_slots] < -1.5)
            if dead_g.any():
                self.active[g_slots[dead_g]] = False
                stats["ghost_decayed"] = int(dead_g.sum().item())

        # --- 4. Metric-Stride Birth on Newly Revealed Uncovered Pixels ---
        if unocc_support > 0.55 and self.depth_reliability > 0.45:
            z_med = float(z_v.median().item())
            stride = max(2, int(round(self.s_metric * float(fx.item()) / max(z_med, 0.1))))
            grid = torch.zeros((H, W), device=self.device, dtype=torch.bool)
            grid[stride // 2 :: stride, stride // 2 :: stride] = True
            # Spawn on newly revealed 3D-adjacent object pixels (handles unseen-backside flips seamlessly!)
            # Accept pixels that are either high-posterior (r_obj > 0.40) OR color-consistent & 3D-adjacent to surface
            p_fg_col = self.lookup_histogram_prob(lab)
            # Newly exposed shaded/unseen backsides: foreground depth (< bg - 4cm) OR color/posterior match!
            fg_depth_gate = (depth > 0.08) & (depth < bg_z_approx - 0.04)
            uncovered = grid & good_n & (r_occ < 0.15) & (alpha_obj < 0.65) & ((r_obj > 0.30) | (p_fg_col > 1.0e-3) | fg_depth_gate)
            if uncovered.any():
                sp_pts = pts_cam[uncovered]
                sp_n = n_obs[uncovered]
                sp_lab = lab[uncovered]
                sp_mu = (sp_pts - self.t) @ self.R
                sp_n_obj = F.normalize(sp_n @ self.R, dim=-1, eps=1e-8)

                # Require strict 3D connectivity to existing object shell: in (0.75*s, 3.2*s)
                # (rejects background clutter while immediately growing onto newly revealed unseen backsides!)
                act_mu = self.mu[self.active]
                d_exist = torch.cdist(sp_mu, act_mu).min(dim=-1).values
                novel = (d_exist > 0.70 * self.s_metric) & (d_exist < 3.2 * self.s_metric)
                if novel.any():
                    sp_pts_n = sp_pts[novel]
                    sp_n_c = sp_n[novel]
                    sp_mu = sp_mu[novel]
                    sp_n_obj = sp_n_obj[novel]
                    sp_lab = sp_lab[novel]
                    M_add = min(sp_mu.shape[0], max_new_per_frame)
                    if sp_mu.shape[0] > M_add:
                        perm = torch.randperm(sp_mu.shape[0], device=self.device)[:M_add]
                        sp_pts_n, sp_n_c = sp_pts_n[perm], sp_n_c[perm]
                        sp_mu, sp_n_obj, sp_lab = sp_mu[perm], sp_n_obj[perm], sp_lab[perm]

                    free_slots = torch.nonzero(~self.active, as_tuple=False).squeeze(-1)
                    if free_slots.numel() < M_add:
                        # First-class merge before eviction
                        stats["merged"] = self.merge_redundant_surfels()
                        free_slots = torch.nonzero(~self.active, as_tuple=False).squeeze(-1)
                    K_add = min(M_add, free_slots.numel())
                    if K_add > 0:
                        slots = free_slots[:K_add]
                        t1_s, t2_s = build_tangent_basis(sp_n_obj[:K_add])
                        sp_pts_k = sp_pts_n[:K_add]
                        sp_n_k = sp_n_c[:K_add]
                        sp_z_k = sp_pts_k[:, 2].clamp(min=0.08)
                        sp_v_k = F.normalize(sp_pts_k, dim=-1, eps=1e-8)
                        cos_f_k = (sp_n_k * sp_v_k).sum(dim=-1).abs().clamp(min=0.28)
                        eff_area_k = ((stride * sp_z_k / float(fx.item())) ** 2) / cos_f_k
                        eff_rad_k = (0.65 * (stride * sp_z_k / float(fx.item()))).clamp(max=1.15 * self.s_metric)
                        self.mu[slots] = sp_mu[:K_add]
                        self.n[slots] = sp_n_obj[:K_add]
                        self.t1[slots] = t1_s
                        self.t2[slots] = t2_s
                        self.scale[slots] = eff_rad_k.unsqueeze(-1).expand(K_add, 2)
                        self.area[slots] = eff_area_k
                        self.color_lab[slots] = sp_lab[:K_add]
                        self.tau[slots] = 1.0 / (0.0025 ** 2)
                        self.log_odds[slots] = 1.2
                        self.active[slots] = True
                        self.is_prior[slots] = False
                        self.hits[slots] = 1
                        stats["spawned"] = K_add

        # Update Lab histogram on confident unoccluded pixels
        conf_fg = (r_obj > 0.75) & (r_occ < 0.15)
        if conf_fg.sum() > 32:
            self.update_histogram(lab[conf_fg], weights=r_obj[conf_fg], ema=0.08)

        return stats

    @torch.no_grad()
    def merge_redundant_surfels(self) -> int:
        """Spatial-hash co-planar surfel merge (precision-weighted) to maintain bounded capacity."""
        idx = torch.nonzero(self.active, as_tuple=False).squeeze(-1)
        if idx.numel() < 128:
            return 0
        cell = 0.7 * self.s_metric
        q_grid = torch.floor(self.mu[idx] / cell).long()
        # Hash 3D integer cell
        h = (q_grid[:, 0] * 73856093) ^ (q_grid[:, 1] * 19349663) ^ (q_grid[:, 2] * 83492791)
        order = torch.argsort(h)
        h_s = h[order]
        idx_s = idx[order]
        dup = h_s[1:] == h_s[:-1]
        if not dup.any():
            return 0
        pairs_a = idx_s[:-1][dup]
        pairs_b = idx_s[1:][dup]
        # Only merge co-planar neighbors
        coplanar = (self.n[pairs_a] * self.n[pairs_b]).sum(dim=-1) > 0.85
        pairs_a = pairs_a[coplanar]
        pairs_b = pairs_b[coplanar]
        if pairs_a.numel() == 0:
            return 0
        # Keep a, precision-fuse b into a, deactivate b
        ta = self.tau[pairs_a]
        tb = self.tau[pairs_b]
        w_b = (tb / (ta + tb).clamp(min=1e-6)).unsqueeze(-1)
        self.mu[pairs_a] = (1.0 - w_b) * self.mu[pairs_a] + w_b * self.mu[pairs_b]
        self.tau[pairs_a] = torch.minimum(ta + 0.5 * tb, torch.full_like(ta, 1.0 / (0.0015 ** 2)))
        self.active[pairs_b] = False
        return int(pairs_b.numel())

    # ------------------------------------------------------------------
    # Science Robotics (SR) Closed-Loop Active Manipulation Hooks
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sr_epistemic_report(self) -> dict[str, object]:
        """Return calibrated SR control signals:
        - pose_std_rot_deg, pose_std_trans_mm (for impedance/compliance gating)
        - unseen_hemisphere_deficit, nbv_dir_obj, nbv_dir_cam (for active wrist-D405 inspection!)
        """
        eig_rot = torch.linalg.eigvalsh(self.Sigma_xi[:3, :3]).clamp(min=0.0)
        eig_tr = torch.linalg.eigvalsh(self.Sigma_xi[3:6, 3:6]).clamp(min=0.0)
        rot_std_deg = float(math.degrees(math.sqrt(eig_rot.max().item())))
        trans_std_mm = float(math.sqrt(eig_tr.max().item()) * 1000.0)

        # Fibonacci sphere of 64 candidate viewing directions in canonical frame
        n_dirs = 64
        i = torch.arange(n_dirs, device=self.device, dtype=torch.float32) + 0.5
        phi = torch.acos(1.0 - 2.0 * i / n_dirs)
        theta = math.pi * (1.0 + 5.0 ** 0.5) * i
        cand = torch.stack([torch.sin(phi) * torch.cos(theta), torch.sin(phi) * torch.sin(theta), torch.cos(phi)], dim=-1)

        if self.observed_dirs:
            obs = torch.stack(self.observed_dirs, dim=0)  # (V, 3)
            max_cos = (cand @ obs.T).max(dim=-1).values  # (64,)
            unseen_score = (1.0 - max_cos.clamp(0.0, 1.0))  # 0 if directly observed, 1 if orthogonal/backside
        else:
            unseen_score = torch.ones(n_dirs, device=self.device)

        # Weight also by high-epistemic surfels facing each direction
        if self.active.any():
            act_n = self.n[self.active]
            act_sigma = torch.sqrt(1.0 / self.tau[self.active].clamp(min=1.0))
            epi_pull = ((cand @ act_n.T).clamp(min=0.0) * act_sigma.unsqueeze(0)).mean(dim=-1)
            score = unseen_score + 10.0 * epi_pull
        else:
            score = unseen_score

        best_idx = int(torch.argmax(score).item())
        nbv_obj = cand[best_idx]
        nbv_cam = F.normalize(self.R @ nbv_obj, dim=0)
        return {
            "num_active_surfels": self.num_active,
            "rot_std_deg": rot_std_deg,
            "trans_std_mm": trans_std_mm,
            "trigger_compliant_grasp": (rot_std_deg > 3.5) or (trans_std_mm > 5.0),
            "unseen_hemisphere_ratio": float((unseen_score > 0.5).float().mean().item()),
            "trigger_wrist_nbv_scan": float(unseen_score.mean().item()) > 0.45,
            "nbv_dir_obj": nbv_obj.cpu().tolist(),
            "nbv_dir_cam": nbv_cam.cpu().tolist(),
        }
