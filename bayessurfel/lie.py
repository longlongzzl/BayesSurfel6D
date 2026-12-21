"""Exact SO(3)/SE(3) Lie group utilities, object-centric updates, and 6D pose metrics."""
from __future__ import annotations
import math
import torch


def skew(v: torch.Tensor) -> torch.Tensor:
    """Return [v]_x for v of shape (..., 3) -> (..., 3, 3)."""
    zero = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    row0 = torch.stack([zero, -vz, vy], dim=-1)
    row1 = torch.stack([vz, zero, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues exponential map so(3) -> SO(3). omega: (..., 3) -> (..., 3, 3)."""
    theta2 = (omega * omega).sum(dim=-1, keepdim=True).unsqueeze(-1)
    theta = torch.sqrt(theta2.clamp(min=1e-16))
    small = theta < 1e-4
    # Taylor expansion around 0 avoids catastrophic cancellation
    A = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0, (1.0 - torch.cos(theta)) / theta2.clamp(min=1e-16))
    K = skew(omega)
    I = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    return I + A * K + B * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Logarithm map SO(3) -> so(3). R: (..., 3, 3) -> (..., 3)."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_theta)
    vee = torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], dim=-1) * 0.5
    sin_theta = torch.sin(theta)
    small = theta < 1e-4
    scale = torch.where(
        small,
        1.0 + (theta * theta) / 6.0,
        theta / sin_theta.clamp(min=1e-7),
    )
    return vee * scale.unsqueeze(-1)


def apply_object_centric_twist(
    R: torch.Tensor,
    t: torch.Tensor,
    c_cam: torch.Tensor,
    xi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply object-centric perturbation xi = [omega; v] around camera-frame centroid c_cam.

    Maps every camera-frame point q -> dR @ (q - c_cam) + c_cam + v,
    so q_new = dR @ (R @ mu + t - c_cam) + c_cam + v
             = (dR @ R) @ mu + (dR @ (t - c_cam) + c_cam + v).
    """
    omega = xi[..., :3]
    v = xi[..., 3:6]
    dR = so3_exp(omega)
    R_new = dR @ R
    t_new = (dR @ (t - c_cam).unsqueeze(-1)).squeeze(-1) + c_cam + v
    return R_new, t_new


def pose_error_metrics(
    R_est: torch.Tensor,
    t_est: torch.Tensor,
    R_gt: torch.Tensor,
    t_gt: torch.Tensor,
    model_pts: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute geodesic rotation error (deg), translation error (mm), ADD (mm), ADD-S (mm)."""
    R_err = R_est.T @ R_gt
    rot_rad = torch.norm(so3_log(R_err)).item()
    rot_deg = math.degrees(rot_rad)
    trans_mm = float(torch.norm(t_est - t_gt).item() * 1000.0)
    out = {"rot_deg": rot_deg, "trans_mm": trans_mm}
    if model_pts is not None and model_pts.numel() > 0:
        p_est = model_pts @ R_est.T + t_est
        p_gt = model_pts @ R_gt.T + t_gt
        add_mm = float(torch.norm(p_est - p_gt, dim=-1).mean().item() * 1000.0)
        # Subsample to <=512 points for exact pairwise ADD-S
        if p_est.shape[0] > 512:
            step = max(1, p_est.shape[0] // 512)
            pe, pg = p_est[::step], p_gt[::step]
        else:
            pe, pg = p_est, p_gt
        dmat = torch.cdist(pe, pg)
        adds_mm = float(dmat.min(dim=-1).values.mean().item() * 1000.0)
        out["add_mm"] = add_mm
        out["adds_mm"] = adds_mm
    return out


def compute_nees(
    R_est: torch.Tensor,
    t_est: torch.Tensor,
    R_gt: torch.Tensor,
    t_gt: torch.Tensor,
    c_cam: torch.Tensor,
    Sigma_xi: torch.Tensor,
) -> float:
    """Compute 6-DoF Normalized Estimation Error Squared (NEES) in object-centric frame.

    Well-calibrated 6-DoF filter => E[NEES] ≈ 6.0 (95% chi2_6 interval: [1.24, 14.45]).
    """
    # Twist xi taking (R_est, t_est) -> (R_gt, t_gt) around c_cam
    dR = R_gt @ R_est.T
    omega_err = so3_log(dR)
    # t_gt = dR @ (t_est - c_cam) + c_cam + v_err
    v_err = t_gt - ((dR @ (t_est - c_cam).unsqueeze(-1)).squeeze(-1) + c_cam)
    e = torch.cat([omega_err, v_err], dim=-1).double()
    S = Sigma_xi.double() + 1e-10 * torch.eye(6, device=Sigma_xi.device, dtype=torch.float64)
    val = (e @ torch.linalg.solve(S, e)).item()
    return float(val)


def compute_auc(errors_mm: list[float], max_thresh_mm: float = 100.0) -> float:
    """Standard BOP / YCB-V / FoundationPose ADD-S AUC up to max_thresh_mm (0..100%)."""
    if not errors_mm:
        return 0.0
    errs = torch.tensor(errors_mm, dtype=torch.float64)
    thresholds = torch.linspace(0.0, max_thresh_mm, 1001, dtype=torch.float64)
    recalls = (errs.unsqueeze(0) <= thresholds.unsqueeze(1)).float().mean(dim=1)
    return float(torch.trapz(recalls, thresholds).item() / max_thresh_mm * 100.0)
