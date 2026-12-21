"""Validated immutable input/output schemas for online fragment verification.

Pure NumPy/stdlib (no PyTorch, OpenCV, GPU, or disk I/O).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


def _as_finite_f64(arr: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite float64 with shape {shape}, got {a.shape}")
    return a.copy()


def _check_pos_float(val: Any, name: str, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        raise ValueError(f"{name} must be finite and {'>= 0' if allow_zero else '> 0'}, got {val!r}")
    return fv


def validate_se3(T: Any, name: str) -> np.ndarray:
    """Validate and return a copy of a proper rigid transform T in SE(3)."""
    a = _as_finite_f64(T, (4, 4), name)
    if not np.allclose(a[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1]")
    R = a[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=3e-3):
        raise ValueError(f"{name} rotation block is not orthonormal")
    if float(np.linalg.det(R)) <= 0.998:
        raise ValueError(f"{name} rotation block must have det == +1 (no reflections)")
    return a


def validate_depth_range(depth_range: tuple[float, float] | None,
                         name: str = "depth_range") -> tuple[float, float] | None:
    """Validate an optional inclusive metric depth range (min_m, max_m)."""
    if depth_range is None:
        return None
    if not isinstance(depth_range, (tuple, list)) or len(depth_range) != 2:
        raise ValueError(f"{name} must be a (min_m, max_m) pair or None")
    lo = _check_pos_float(depth_range[0], f"{name}[0]")
    hi = _check_pos_float(depth_range[1], f"{name}[1]")
    if float(np.float32(lo)) < float(np.finfo(np.float32).tiny) or hi <= lo:
        raise ValueError(f"{name} must satisfy 0 < min_m < max_m in float32, got {(lo, hi)}")
    return (lo, hi)


@dataclass(frozen=True)
class CalibratedView:
    """Immutable calibrated depth view from the same trajectory.

    `T_cur_from_view` maps rigid-object 3D points from this view's world frame
    into the current verification frame (`p_cur = T_cur_from_view @ p_view`).
    Omit (`None`) for views already in the current frame.
    """

    view_id: str
    depth_m: np.ndarray
    K: np.ndarray
    T_world_cam: np.ndarray
    T_cur_from_view: np.ndarray | None = None
    depth_range: tuple[float, float] | None = None
    trajectory_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.view_id, str) or not self.view_id.strip():
            raise ValueError("view_id must be a non-empty string")
        d = np.asarray(self.depth_m, dtype=np.float64)
        if d.ndim != 2 or d.shape[0] < 2 or d.shape[1] < 2:
            raise ValueError(f"depth_m must be 2D (H, W) with H,W>=2, got {d.shape}")
        dc = d.copy()
        dc.setflags(write=False)
        K = _as_finite_f64(self.K, (3, 3), "K")
        if K[0, 0] <= 0.0 or K[1, 1] <= 0.0 or not np.allclose(K[2], (0.0, 0.0, 1.0), atol=1e-6):
            raise ValueError("K must be a valid pinhole intrinsic matrix with fx, fy > 0")
        Twc = validate_se3(self.T_world_cam, "T_world_cam")
        Tcv = np.eye(4, dtype=np.float64) if self.T_cur_from_view is None else validate_se3(self.T_cur_from_view, "T_cur_from_view")
        dr = validate_depth_range(self.depth_range)
        if self.trajectory_id is not None and (not isinstance(self.trajectory_id, str) or not self.trajectory_id.strip()):
            raise ValueError("trajectory_id must be None or a non-empty string")
        object.__setattr__(self, "depth_m", dc)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "T_world_cam", Twc)
        object.__setattr__(self, "T_cur_from_view", Tcv)
        object.__setattr__(self, "depth_range", dr)

    @property
    def T_cur_cam(self) -> np.ndarray:
        return self.T_cur_from_view @ self.T_world_cam


@dataclass(frozen=True)
class FragmentInput:
    """Immutable 3D point cloud of one candidate fragment in the current frame."""

    fragment_id: str
    points_w: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.fragment_id, str) or not self.fragment_id.strip():
            raise ValueError("fragment_id must be a non-empty string")
        p = np.asarray(self.points_w, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] < 3 or not np.isfinite(p).all():
            raise ValueError(f"points_w for {self.fragment_id!r} must be finite (N>=3, 3), got {p.shape}")
        pc = p.copy()
        pc.setflags(write=False)
        object.__setattr__(self, "points_w", pc)


@dataclass(frozen=True)
class VerifyConfig:
    """Metric thresholds (metres / degrees / fractions) for fragment verification."""

    min_elongated_span_m: float = 0.035
    min_elongation: float = 2.3
    min_short_span_m: float = 0.012
    min_axis_span_m: float = 0.025
    max_axis_angle_deg: float = 15.0
    max_lat_offset_m: float = 0.008
    max_skew_dist_m: float = 0.008
    max_joint_rad_p95_m: float = 0.011
    max_radius_diff_m: float = 0.0045
    max_axial_overlap_m: float = 0.006
    n_gap_samples: int = 25
    hit_tol_m: float = 0.005
    occ_tol_m: float = 0.005
    free_tol_m: float = 0.008
    max_gap_free_frac: float = 0.10
    min_gap_occ_or_hit_frac: float = 0.60
    require_bridge: bool = True
    min_bridge_hit_frac: float = 0.25
    bridge_touch_m: float = 0.004
    bridge_cc_eps_m: float = 0.004
    max_tube_radius_m: float = 0.012
    min_anchor_hits: int = 12
    anchor_hit_tol_m: float = 0.006
    max_anchor_free_frac: float = 0.22
    crossing_max_sep_m: float = 0.040
    crossing_seg_pad_m: float = 0.010
    crossing_exclusion_m: float = 0.018
    min_safe_span_m: float = 0.015
    occluder_match_m: float = 0.012
    min_dual_view_hits: int = 25
    max_cc_points: int = 3000

    def __post_init__(self) -> None:
        int_fields = ("n_gap_samples", "min_anchor_hits", "min_dual_view_hits", "max_cc_points")
        for k, v in self.__dict__.items():
            if isinstance(v, bool):
                continue
            if k in int_fields:
                if not isinstance(v, int) or v < 1:
                    raise ValueError(f"{k} must be int >= 1, got {v!r}")
            else:
                _check_pos_float(v, k, allow_zero=(k == "max_gap_free_frac" or k == "max_axial_overlap_m"))


@dataclass(frozen=True)
class ViewAudit:
    view_id: str
    role: str
    status: str
    anchor_inb: int
    anchor_hits: int
    anchor_occ: int
    anchor_free: int
    anchor_free_frac: float
    trajectory_id: str | None = None


@dataclass(frozen=True)
class PairEvidence:
    pair: tuple[str, str]
    decision: str
    status: str
    reason: str
    endpoints_used: tuple[int, int]
    gap_endpoints_w: tuple[tuple[float, float, float], tuple[float, float, float]]
    min_dist_m: float
    ep_dist_m: float
    angle_deg: float
    lat_offset_m: float
    skew_dist_m: float
    dr_med_m: float
    joint_rad_med_m: float
    joint_rad_p95_m: float
    joint_span_m: float
    axial_overlap_m: float
    gates: dict[str, bool]
    occlusion_consistent: bool
    free_space_refuted: bool
    free_space_evidence: dict[str, Any]
    bridge_evidence: dict[str, Any]
    competing_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class CrossingZone:
    pair: tuple[str, str]
    sep_3d_m: float
    surface_clearance_proxy_m: float
    acute_angle_deg: float
    point_a_w: tuple[float, float, float]
    point_b_w: tuple[float, float, float]
    u_a_m: float
    u_b_m: float
    exclusion_half_width_m: float
    view_depth_order: dict[str, str]
    up_axis_order: str | None = None


@dataclass(frozen=True)
class MatchGroup:
    group_id: str
    member_ids: tuple[str, ...]
    is_merged: bool
    status: str
    n_pts: int
    center_w: tuple[float, float, float]
    axis_w: tuple[float, float, float]
    span_m: float
    rad_med_m: float
    rad_p95_m: float
    visible_intervals_m: tuple[tuple[float, float], ...]
    visible_endpoints_w: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]
    occluded_gap_intervals_m: tuple[tuple[float, float], ...]
    safe_intervals_m: tuple[tuple[float, float], ...]
    exclusion_zones_m: tuple[tuple[float, float, str, str], ...]
    flags: tuple[str, ...]


@dataclass(frozen=True)
class FragmentVerifyResult:
    schema_version: str
    trajectory_id: str | None
    accepted_matches: tuple[tuple[str, str], ...]
    rejected_pairs: tuple[tuple[str, str, str], ...]
    groups: tuple[MatchGroup, ...]
    pairs: tuple[PairEvidence, ...]
    crossings: tuple[CrossingZone, ...]
    view_audits: tuple[ViewAudit, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def r3(v: np.ndarray) -> tuple[float, float, float]:
    return (round(float(v[0]), 6), round(float(v[1]), 6), round(float(v[2]), 6))


def rf(x: float, nd: int = 6) -> float:
    return round(float(x), nd)
