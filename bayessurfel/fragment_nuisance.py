"""Pure-CPU fixed-tick nuisance model, exclusive support partition, and provenance classifier.

Strictly NumPy/SciPy/stdlib only (no torch, cv2, CUDA, disk I/O, or external tracker imports).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# Fixed integer quantization constants (exact INT32 arithmetic, zero renormalization)
TICK_M: float = 0.00025          # 0.25 mm per integer depth tick
DEFAULT_TAU_TICKS: int = 16      # 4.0 mm deadzone
DEFAULT_SIGMA_TICKS: int = 32    # 8.0 mm ramp width (64 / 32 = 2 exact!)
DEFAULT_S_MAX_TICKS: int = 8     # +/-2.0 mm shared signed-depth slack
LOCAL_MAX_Q: int = 64            # Exact integer range [0, 64] per block
WEIGHT_DENOM: int = 8192         # Fixed-capacity weight denominator
MAX_CLUSTERS: int = 4
MAX_REPS: int = 2
BLOCKS_PER_REP: int = 32
DEFAULT_Q_BUDGET: int = 16

PROVENANCE_CLASSES = (
    "same",
    "distinct",
    "potentially_dependent",
    "unavailable",
    "conflicting",
)

STATE_TRACKED = (0, "T")
STATE_ABSTAIN = (0, "N")
STATE_OCCLUDED = (1, "N")


def to_depth_ticks(depth_m: np.ndarray | float, tick_m: float = TICK_M) -> np.ndarray:
    """Convert metric depth (m) to signed integer ticks (round-nearest-even)."""
    arr = np.asarray(depth_m, dtype=np.float64)
    return np.rint(arr / float(tick_m)).astype(np.int64)


def one_sided_ramps_ticks(
    d_ticks: np.ndarray | int,
    tau_ticks: int = DEFAULT_TAU_TICKS,
    sigma_ticks: int = DEFAULT_SIGMA_TICKS,
    local_max_q: int = LOCAL_MAX_Q,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clipped free-space F_h and penetration P_h ramps in exact integer units [0, local_max_q].

    d = z_h - (z + s): d < 0 closer (free-space violation F), d > 0 farther (penetration P).
    When local_max_q == 64 and sigma_ticks == 32, scale factor is exact integer 2.
    """
    d = np.asarray(d_ticks, dtype=np.int64)
    if local_max_q % sigma_ticks == 0:
        slope = local_max_q // sigma_ticks
        free_q = np.clip((-d - tau_ticks) * slope, 0, local_max_q)
        pen_q = np.clip((d - tau_ticks) * slope, 0, local_max_q)
    else:
        free_q = np.clip(np.rint((-d - tau_ticks) * (local_max_q / float(sigma_ticks))).astype(np.int64), 0, local_max_q)
        pen_q = np.clip(np.rint((d - tau_ticks) * (local_max_q / float(sigma_ticks))).astype(np.int64), 0, local_max_q)
    return free_q, pen_q


def block_loss_ticks(
    z_h_ticks: np.ndarray | int,
    z_obs_ticks: np.ndarray | int,
    s_ticks: np.ndarray | int = 0,
    *,
    tau_ticks: int = DEFAULT_TAU_TICKS,
    sigma_ticks: int = DEFAULT_SIGMA_TICKS,
    local_max_q: int = LOCAL_MAX_Q,
) -> np.ndarray:
    """Exact tracked unoccluded loss ell_h(0, T, s) = F_h + P_h in [0, local_max_q]."""
    d = np.asarray(z_h_ticks, dtype=np.int64) - (np.asarray(z_obs_ticks, dtype=np.int64) + np.asarray(s_ticks, dtype=np.int64))
    free_q, pen_q = one_sided_ramps_ticks(d, tau_ticks=tau_ticks, sigma_ticks=sigma_ticks, local_max_q=local_max_q)
    return np.clip(free_q + pen_q, 0, local_max_q)


@dataclass(frozen=True)
class SupportPartition:
    """Exclusive support partition de-aliasing inlier ratio, observability, and identity confidence."""
    n_oob: int
    n_invalid: int
    n_filtered: int
    n_occ: int
    n_unknown: int
    n_match: int
    n_free: int
    n_residual: int
    identity_confidence: float | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("n_oob", self.n_oob),
            ("n_invalid", self.n_invalid),
            ("n_filtered", self.n_filtered),
            ("n_occ", self.n_occ),
            ("n_unknown", self.n_unknown),
            ("n_match", self.n_match),
            ("n_free", self.n_free),
            ("n_residual", self.n_residual),
        ):
            if val < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")

    @property
    def n_total(self) -> int:
        return (
            self.n_oob + self.n_invalid + self.n_filtered + self.n_occ
            + self.n_unknown + self.n_match + self.n_free + self.n_residual
        )

    @property
    def n_observable(self) -> int:
        return self.n_match + self.n_free + self.n_residual

    @property
    def observable_fraction(self) -> float:
        return (self.n_observable / float(self.n_total)) if self.n_total > 0 else 0.0

    @property
    def geometric_inlier_ratio(self) -> float | None:
        """Strictly uses observable denominator (n_match + n_free + n_residual); never aliased."""
        if self.n_observable == 0:
            return None
        return self.n_match / float(self.n_observable)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_observable": self.n_observable,
            "n_oob": self.n_oob,
            "n_invalid": self.n_invalid,
            "n_filtered": self.n_filtered,
            "n_occ": self.n_occ,
            "n_unknown": self.n_unknown,
            "n_match": self.n_match,
            "n_free": self.n_free,
            "n_residual": self.n_residual,
            "observable_fraction": self.observable_fraction,
            "geometric_inlier_ratio": self.geometric_inlier_ratio,
            "identity_confidence": self.identity_confidence,
        }


def classify_edge_motion_block(
    normals_xy: np.ndarray,
    flow_xy: np.ndarray,
    *,
    min_obs: int = 4,
    min_rank_ratio: float = 0.15,
    max_sign_conflict_frac: float = 0.25,
    min_normal_proj_frac: float = 0.30,
) -> tuple[str, tuple[tuple[int, str], ...]]:
    """Classify boundary normal-motion block into P_b subset (p1_edge_motion abstention)."""
    n_xy = np.asarray(normals_xy, dtype=np.float64)
    f_xy = np.asarray(flow_xy, dtype=np.float64)
    if n_xy.ndim != 2 or f_xy.ndim != 2 or n_xy.shape != f_xy.shape or n_xy.shape[1] != 2:
        raise ValueError("normals_xy and flow_xy must have matching shape (N, 2)")
    if n_xy.shape[0] < min_obs:
        return "underconstrained", (STATE_ABSTAIN,)

    n_norm = np.linalg.norm(n_xy, axis=1, keepdims=True)
    f_norm = np.linalg.norm(f_xy, axis=1)
    valid = (n_norm[:, 0] > 1e-8) & np.isfinite(f_norm) & np.all(np.isfinite(n_xy), axis=1)
    if int(valid.sum()) < min_obs:
        return "underconstrained", (STATE_ABSTAIN,)

    n_u = n_xy[valid] / n_norm[valid]
    f_v = f_xy[valid]
    fn_v = f_norm[valid]

    sv = np.linalg.svd(n_u, compute_uv=False)
    if sv[0] <= 1e-9 or (sv[1] / sv[0]) < min_rank_ratio:
        return "underconstrained", (STATE_ABSTAIN,)

    vn = np.sum(n_u * f_v, axis=1)
    moving = fn_v > 1e-6
    if int(moving.sum()) >= min_obs:
        frac_normal = float(np.median(np.abs(vn[moving]) / fn_v[moving]))
        if frac_normal < min_normal_proj_frac:
            return "tangential", (STATE_ABSTAIN,)

    nz = np.abs(vn) > 1e-5
    if int(nz.sum()) >= min_obs:
        pos = int((vn[nz] > 0).sum())
        neg = int((vn[nz] < 0).sum())
        minor_frac = min(pos, neg) / float(pos + neg)
        if minor_frac > max_sign_conflict_frac:
            return "conflict", (STATE_ABSTAIN,)

    return "accepted", (STATE_TRACKED, STATE_OCCLUDED)


def classify_exposure_provenance(
    depth_a: np.ndarray | None,
    depth_b: np.ndarray | None,
    *,
    T_a: np.ndarray | None = None,
    T_b: np.ndarray | None = None,
    src_frame_a: int | None = None,
    src_frame_b: int | None = None,
    exact_abs_tol_m: float = 1e-6,
    min_valid_px: int = 16,
    trans_same_tol_m: float = 1e-3,
    rot_same_tol_deg: float = 0.25,
    dep_trans_m: float = 0.015,
    dep_rot_deg: float = 8.0,
) -> str:
    """raw_depth_match_v2 5-class provenance classifier (raw unclipped depth before metadata)."""
    if depth_a is None or depth_b is None:
        return "unavailable"
    da = np.asarray(depth_a, dtype=np.float64)
    db = np.asarray(depth_b, dtype=np.float64)
    if da.shape != db.shape or da.size == 0:
        return "unavailable"
    va = np.isfinite(da) & (da > 0.0)
    vb = np.isfinite(db) & (db > 0.0)
    both = va & vb
    if int(va.sum()) < min_valid_px or int(vb.sum()) < min_valid_px:
        return "unavailable"

    dt_m: float | None = None
    dr_deg: float | None = None
    if T_a is not None and T_b is not None:
        Ta = np.asarray(T_a, dtype=np.float64)
        Tb = np.asarray(T_b, dtype=np.float64)
        if Ta.shape == (4, 4) and Tb.shape == (4, 4) and np.all(np.isfinite(Ta)) and np.all(np.isfinite(Tb)):
            dt_m = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
            Rrel = Ta[:3, :3].T @ Tb[:3, :3]
            tr = float(np.clip((np.trace(Rrel) - 1.0) * 0.5, -1.0, 1.0))
            dr_deg = float(np.degrees(np.arccos(tr)))

    same_mask = np.array_equal(va, vb)
    raw_match = False
    if same_mask and int(both.sum()) >= min_valid_px:
        max_diff = float(np.max(np.abs(da[both] - db[both])))
        raw_match = max_diff <= exact_abs_tol_m

    if raw_match:
        if dt_m is not None and dr_deg is not None:
            if dt_m > trans_same_tol_m or dr_deg > rot_same_tol_deg:
                return "conflicting"
        return "same"

    if src_frame_a is not None and src_frame_b is not None and src_frame_a == src_frame_b:
        return "potentially_dependent"
    if dt_m is not None and dr_deg is not None:
        if dt_m <= dep_trans_m and dr_deg <= dep_rot_deg:
            return "potentially_dependent"

    return "distinct"


def build_zero_padded_weights(
    raw_weights: Sequence[Sequence[Sequence[int]]],
    *,
    max_clusters: int = MAX_CLUSTERS,
    max_reps: int = MAX_REPS,
    blocks_per_rep: int = BLOCKS_PER_REP,
    denom: int = WEIGHT_DENOM,
) -> np.ndarray:
    """Pack integer weights into fixed-capacity (C, R, B) array with zero-padding (NO renormalization)."""
    out = np.zeros((max_clusters, max_reps, blocks_per_rep), dtype=np.int32)
    if len(raw_weights) > max_clusters:
        raise ValueError(f"Too many clusters: {len(raw_weights)} > {max_clusters}")
    for c, reps in enumerate(raw_weights):
        if len(reps) > max_reps:
            raise ValueError(f"Cluster {c} has too many reps: {len(reps)} > {max_reps}")
        for r, blk in enumerate(reps):
            if len(blk) > blocks_per_rep:
                raise ValueError(f"Cluster {c} rep {r} has too many blocks: {len(blk)} > {blocks_per_rep}")
            for b, w in enumerate(blk):
                wi = int(w)
                if wi < 0:
                    raise ValueError(f"Negative weight at ({c},{r},{b}): {wi}")
                out[c, r, b] = wi
    max_sum = int(sum(int(out[c].sum(axis=-1).max()) for c in range(max_clusters)))
    if max_sum > denom:
        raise ValueError(f"Sum of max cluster weights {max_sum} exceeds fixed denominator {denom}")
    return out
