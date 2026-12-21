"""WP-7B regression tests: high-K forced SAM2 object must never be silently dropped (K=4, 7, 16)."""
from __future__ import annotations

import pytest

from bayessurfel_v15.scheduler_v15 import DynamicMultiObjectScheduler, SchedulerConfig


@pytest.mark.parametrize("K", [4, 7, 16])
def test_forced_object_never_dropped_at_high_k(K: int) -> None:
    cfg = SchedulerConfig(sam_occ_stride=2, sam_base_stride=4, sam_calm_stride=8, sam_piggyback_margin=1)
    sched = DynamicMultiObjectScheduler(K_obj=K, cfg=cfg)
    active = list(range(K))
    health = [{"state": "CLEAN_LOCKED"} for _ in range(K)]

    # Mark all objects fresh at frame 10
    for m in active:
        sched.last_sam_frame[m] = 10
    sched.last_global_sam_frame = 10

    # Force object 0 immediately at frame 11 (deadlines[0] == 7 >> margin 1)
    # While object 1 is already due to ensure due is non-empty!
    sched.last_sam_frame[1] = 0
    sched.force_next_sam(0)
    chosen = sched.choose_sam2_subset(11, active, health)
    assert 0 in chosen, f"K={K}: forced object 0 dropped! chosen={chosen}"
    assert 1 in chosen, f"K={K}: due object 1 missing! chosen={chosen}"


def test_max_wait_fairness_prevents_starvation() -> None:
    cfg = SchedulerConfig(sam_occ_stride=2, sam_base_stride=4, sam_calm_stride=8, sam_piggyback_margin=1)
    sched = DynamicMultiObjectScheduler(K_obj=6, cfg=cfg)
    active = list(range(6))
    health = [{"state": "CLEAN_LOCKED"} for _ in range(6)]
    for m in active:
        sched.last_sam_frame[m] = 10
    sched.last_sam_frame[2] = 1  # age=9 >= max_wait=8
    sched.last_sam_frame[3] = 0  # due trigger
    sched.last_global_sam_frame = 10
    chosen = sched.choose_sam2_subset(12, active, health)
    assert 2 in chosen and 3 in chosen
