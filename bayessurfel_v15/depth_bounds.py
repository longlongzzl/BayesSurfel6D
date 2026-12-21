"""Validated per-sensor / per-frame metric depth bounds for BayesSurfel-v15.

When both `min_depth_m` and `max_depth_m` are `None` (default), every site
keeps the exact legacy `pose-v0.1.0` thresholds and strict/non-strict operators
so default and primary-camera behavior stay unchanged. When an explicit bound
is configured (e.g. `min_depth_m=0.07`, `max_depth_m=0.50` for RealSense D405),
every tracker, CUDA kernel, SAM2, XFeat, RoMa, and surfel-pool depth check
uses the same validated inclusive range `[lo, hi]` and rejects `0`, negative,
`NaN`, `Inf`, and out-of-range depths.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Optional, Tuple

import numpy as np
import torch

_LEGACY_MAX_NEAR_M = 0.12
_LEGACY_MIN_FAR_M = 2.60
_LEGACY_FAR_SENTINEL = 1.0e9


def _gt_f32(val: float) -> float:
    return float(np.nextafter(np.float32(val), np.float32(math.inf)))


def _lt_f32(val: float) -> float:
    return float(np.nextafter(np.float32(val), np.float32(-math.inf)))


def _check_positive_finite(name: str, val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite positive float or None, got {val!r}")
    fv = float(val)
    if (not math.isfinite(fv)) or fv <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return fv


@dataclass(frozen=True)
class DepthBounds:
    """Immutable, validated depth-range specification for a single frame/sensor."""

    min_depth_m: Optional[float] = None
    max_depth_m: Optional[float] = None

    def __post_init__(self) -> None:
        lo = _check_positive_finite("min_depth_m", self.min_depth_m)
        hi = _check_positive_finite("max_depth_m", self.max_depth_m)
        if lo is not None and float(np.float32(lo)) < float(np.finfo(np.float32).tiny):
            raise ValueError(f"min_depth_m ({lo}) is subnormal or underflows float32")
        if hi is not None and (not math.isfinite(float(np.float32(hi))) or float(np.float32(hi)) < float(np.finfo(np.float32).tiny)):
            raise ValueError(f"max_depth_m ({hi}) overflows or is subnormal in float32")
        if lo is not None and hi is not None:
            if hi <= lo or float(np.float32(hi)) <= float(np.float32(lo)):
                raise ValueError(f"max_depth_m ({hi}) must be > min_depth_m ({lo}) in float32")
        if lo is not None and hi is None and lo >= _LEGACY_MIN_FAR_M:
            raise ValueError(
                f"min_depth_m ({lo}) must be < legacy far limit {_LEGACY_MIN_FAR_M} m "
                "unless max_depth_m is also specified"
            )
        if hi is not None and lo is None and hi <= _LEGACY_MAX_NEAR_M:
            raise ValueError(
                f"max_depth_m ({hi}) must be > legacy near limit {_LEGACY_MAX_NEAR_M} m "
                "unless min_depth_m is also specified"
            )
        object.__setattr__(self, "min_depth_m", lo)
        object.__setattr__(self, "max_depth_m", hi)

    @property
    def is_default(self) -> bool:
        return self.min_depth_m is None and self.max_depth_m is None

    @property
    def ingest_min_f32(self) -> float:
        return float(np.float32(self.min_depth_m)) if self.min_depth_m is not None else 0.0

    @property
    def ingest_max_f32(self) -> float:
        return float(np.float32(self.max_depth_m)) if self.max_depth_m is not None else 4.0

    # Inclusive [lo, hi] float32 pairs for CUDA kernels (exact legacy parity via nextafter when None).
    def pair_f32(
        self,
        legacy_lo: float,
        legacy_hi: Optional[float],
        *,
        strict_lo: bool = False,
        strict_hi: bool = False,
    ) -> Tuple[float, float]:
        if self.min_depth_m is not None:
            lo = float(np.float32(self.min_depth_m))
        else:
            lo = _gt_f32(legacy_lo) if strict_lo else float(np.float32(legacy_lo))
        if self.max_depth_m is not None:
            hi = float(np.float32(self.max_depth_m))
        elif legacy_hi is None:
            hi = _LEGACY_FAR_SENTINEL
        else:
            hi = _lt_f32(legacy_hi) if strict_hi else float(np.float32(legacy_hi))
        return lo, hi

    def min_ok(self, z: float, legacy_lo: float, *, strict: bool = True) -> bool:
        if not math.isfinite(z):
            return False
        if self.min_depth_m is not None:
            return z >= float(np.float32(self.min_depth_m))
        return (z > legacy_lo) if strict else (z >= legacy_lo)

    def valid_torch(
        self,
        depth: torch.Tensor,
        legacy_lo: float,
        legacy_hi: Optional[float],
        *,
        strict_lo: bool = True,
        strict_hi: bool = True,
    ) -> torch.Tensor:
        lo, hi = self.pair_f32(legacy_lo, legacy_hi, strict_lo=strict_lo, strict_hi=strict_hi)
        if self.max_depth_m is None and legacy_hi is None:
            return torch.isfinite(depth) & (depth >= lo)
        return torch.isfinite(depth) & (depth >= lo) & (depth <= hi)

    def valid_np(
        self,
        depth: np.ndarray,
        legacy_lo: float = 0.10,
        legacy_hi: float = 2.80,
        *,
        strict_lo: bool = True,
        strict_hi: bool = True,
    ) -> np.ndarray:
        d = np.asarray(depth, dtype=np.float32)
        lo, hi = self.pair_f32(legacy_lo, legacy_hi, strict_lo=strict_lo, strict_hi=strict_hi)
        return np.isfinite(d) & (d >= np.float32(lo)) & (d <= np.float32(hi))

    def sanitize_depth_torch(self, d_raw: torch.Tensor) -> torch.Tensor:
        if self.is_default:
            return torch.where(torch.isfinite(d_raw), d_raw, 0.0)
        lo, hi = self.pair_f32(0.0, 4.0)
        ok = torch.isfinite(d_raw) & (d_raw > 0.0) & (d_raw >= lo) & (d_raw <= hi)
        return torch.where(ok, d_raw, 0.0)

    def roma_pair(self) -> Tuple[float, float]:
        # _sample_clean_depth_3x3 uses strict `(z_nb > z_min) & (z_nb < z_max)`.
        lo = _lt_f32(self.min_depth_m) if self.min_depth_m is not None else 0.10
        hi = _gt_f32(self.max_depth_m) if self.max_depth_m is not None else 2.60
        return lo, hi

    def to_dict(self) -> dict:
        return {
            "min_depth_m": self.min_depth_m,
            "max_depth_m": self.max_depth_m,
            "is_default": self.is_default,
        }


DEFAULT_DEPTH_BOUNDS = DepthBounds()


def resolve_depth_bounds(
    min_depth_m: Optional[float] = None,
    max_depth_m: Optional[float] = None,
    *,
    sensor: Optional[str] = None,
    sensor_map: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
) -> DepthBounds:
    """Resolve explicit bounds or a named sensor entry into a `DepthBounds`."""
    if sensor is not None:
        if min_depth_m is not None or max_depth_m is not None:
            raise ValueError("Specify either `sensor` or explicit `min_depth_m`/`max_depth_m`, not both")
        if not sensor_map or sensor not in sensor_map:
            known = sorted(sensor_map.keys()) if sensor_map else []
            raise KeyError(f"Unknown sensor {sensor!r}; configured sensor_depth_ranges={known}")
        pair = sensor_map[sensor]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"sensor_depth_ranges[{sensor!r}] must be a (min_depth_m, max_depth_m) pair")
        return DepthBounds(pair[0], pair[1])
    if min_depth_m is None and max_depth_m is None:
        return DEFAULT_DEPTH_BOUNDS
    return DepthBounds(min_depth_m, max_depth_m)
