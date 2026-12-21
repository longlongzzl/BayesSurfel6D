"""Immutable schemas for optional multi-view consistency & axial observability audit.

Pure NumPy/stdlib (no PyTorch, OpenCV, GPU, or disk I/O).
Designed alongside `bayessurfel.fragment_schema` without altering any existing
`verify_fragments` contract, default, or return value.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from bayessurfel.fragment_schema import FragmentVerifyResult, _check_pos_float


@dataclass(frozen=True)
class ConsistencyConfig:
    """Metric thresholds for multi-reference consistency and geometry-transfer gates."""

    max_free_frac_1px: float = 0.08
    max_rev_free_frac_1px: float = 0.08
    max_self_occ_frac: float = 0.12
    max_abs_hit_res_med_m: float = 0.0020
    max_hit_res_abs_med_m: float = 0.0018
    max_rev_abs_hit_res_med_m: float = 0.0022
    hit_res_pitch_factor: float = 1.6
    max_ref_res_spread_m: float = 0.0025
    max_ref_self_occ_spread: float = 0.14
    min_consistent_ref_views: int = 2
    min_rev_points: int = 20
    axial_probe_shift_m: float = 0.010
    min_probe_ff1: float = 0.05
    min_probe_ff0_delta: float = 0.08
    end_probe_offsets_m: tuple[float, float] = (0.005, 0.009)
    end_probe_free_frac: float = 0.60
    end_probe_occ_frac: float = 0.35
    end_probe_hit_frac: float = 0.35
    tip_search_margin_m: float = 0.020
    max_axial_tip_shift_m: float = 0.005
    max_axial_tip_spread_m: float = 0.005
    require_bilateral_axial_for_transfer: bool = True
    reject_stale_verify_result: bool = False

    def __post_init__(self) -> None:
        int_fields = ("min_consistent_ref_views", "min_rev_points")
        for k, v in self.__dict__.items():
            if isinstance(v, bool):
                continue
            if k in int_fields:
                if not isinstance(v, int) or v < 1:
                    raise ValueError(f"{k} must be int >= 1, got {v!r}")
            elif k == "end_probe_offsets_m":
                if not isinstance(v, tuple) or len(v) != 2:
                    raise ValueError("end_probe_offsets_m must be a 2-tuple of positive floats")
                lo = _check_pos_float(v[0], "end_probe_offsets_m[0]")
                hi = _check_pos_float(v[1], "end_probe_offsets_m[1]")
                if hi <= lo:
                    raise ValueError("end_probe_offsets_m must be strictly increasing")
            else:
                _check_pos_float(v, k, allow_zero=False)


@dataclass(frozen=True)
class ViewSupportMetrics:
    """Per-view forward/reverse support, free-space, occlusion, and cross-view deltas."""

    view_id: str
    role: str
    status: str
    n_pts: int
    inb: int
    valid: int
    hit: int
    occ: int
    free: int
    inv: int
    unocc: int
    free_frac: float
    free_1px: int
    free_frac_1px: float
    occ_frac: float
    self_occ: int
    self_occ_frac: float
    other_occ: int
    hit_res_med_m: float | None
    hit_res_abs_med_m: float | None
    occ_depth_med_m: float | None
    px_pitch_med_m: float | None
    rev_n: int = 0
    rev_hit: int = 0
    rev_free_frac_1px: float | None = None
    rev_hit_res_med_m: float | None = None
    rev_hit_res_abs_med_m: float | None = None
    rev_px_pitch_med_m: float | None = None
    delta_free_frac_vs_ref_med: float | None = None
    delta_occ_frac_vs_ref_med: float | None = None
    delta_self_occ_frac_vs_ref_med: float | None = None
    delta_hit_res_med_m_vs_ref_med: float | None = None
    delta_occ_frac_vs_cur_min: float | None = None
    is_duplicate_exposure: bool = False
    duplicate_of_view_id: str | None = None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class AxialObservability:
    """Purely geometric along-axis and cross-sectional observability summary."""

    axis_w: tuple[float, float, float]
    center_fit_w: tuple[float, float, float] | None
    radius_fit_m: float | None
    cyl_arc_deg: float | None
    transverse_cond: float | None
    probe_shift_m: float
    fwd_plus_u_observable: bool
    fwd_minus_u_observable: bool
    fwd_plus_u_ff1: float | None
    fwd_minus_u_ff1: float | None
    plus_u_end_cur: str
    minus_u_end_cur: str
    plus_u_end_ref: str
    minus_u_end_ref: str
    plus_u_ref_shift_m: float | None
    minus_u_ref_shift_m: float | None
    max_abs_tip_shift_m: float | None
    tip_shift_exceeded: bool
    axial_status: str
    roll_observable: bool
    unconstrained_axes_w: tuple[tuple[float, float, float], ...]
    reasons: tuple[str, ...] = ()
    per_view_plus_u_end: dict[str, str] | None = None
    per_view_minus_u_end: dict[str, str] | None = None
    per_view_plus_u_shift_m: dict[str, float | None] | None = None
    per_view_minus_u_shift_m: dict[str, float | None] | None = None
    plus_u_shift_spread_m: float | None = None
    minus_u_shift_spread_m: float | None = None
    tip_shift_spread_exceeded: bool = False
    tip_inconsistent_views: tuple[str, ...] = ()


@dataclass(frozen=True)
class FragmentConsistencyAudit:
    """Multi-reference consistency and axial observability for one fragment."""

    fragment_id: str
    ref_consistency: str
    n_ref_total: int
    n_ref_consistent: int
    n_ref_inconsistent: int
    n_ref_occluded: int
    n_ref_oob: int
    needs_additional_view: bool
    per_view: tuple[ViewSupportMetrics, ...]
    axial: AxialObservability | None
    reasons: tuple[str, ...] = ()
    n_ref_unique: int = 0
    n_ref_duplicates: int = 0


@dataclass(frozen=True)
class PairConsistencyAudit:
    """Separates `verify_fragments` identity pairing from geometry-transfer evidence."""

    pair: tuple[str, str]
    identity_decision: str
    identity_status: str
    identity_reason: str
    identity_credible: bool
    allow_geometry_transfer: bool
    evidence_tier: str
    needs_additional_view: bool
    ref_consistency: str
    n_ref_total: int
    n_ref_consistent: int
    n_ref_inconsistent: int
    n_ref_occluded: int
    n_ref_oob: int
    per_view: tuple[ViewSupportMetrics, ...]
    axial: AxialObservability | None
    block_reasons: tuple[str, ...] = ()
    info_flags: tuple[str, ...] = ()
    n_ref_unique: int = 0
    n_ref_duplicates: int = 0


@dataclass(frozen=True)
class FragmentConsistencyResult:
    """Top-level read-only result returned by `audit_fragment_consistency`."""

    schema_version: str
    trajectory_id: str | None
    verify_result: FragmentVerifyResult
    credible_matches: tuple[tuple[str, str], ...]
    geometry_transfer_matches: tuple[tuple[str, str], ...]
    needs_view_matches: tuple[tuple[str, str], ...]
    contradictory_pairs: tuple[tuple[str, str], ...]
    fragments: tuple[FragmentConsistencyAudit, ...]
    pairs: tuple[PairConsistencyAudit, ...]
    caveats: tuple[str, ...]
    verify_result_recomputed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def opt_rf(val: float | None, nd: int = 6) -> float | None:
    return None if val is None else round(float(val), nd)
