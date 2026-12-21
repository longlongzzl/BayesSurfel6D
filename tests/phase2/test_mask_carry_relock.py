"""WP-1 Gate: Post-Step-9B mask-carry cache semantics & scheduler force-refresh."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bayessurfel_v15.scheduler_v15 import DynamicMultiObjectScheduler, SchedulerConfig
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config


def test_scheduler_force_next_sam_bypasses_cooldown() -> None:
    sched = DynamicMultiObjectScheduler(K_obj=2, cfg=SchedulerConfig(sam_occ_stride=3, sam_base_stride=4))
    sched.on_object_init(0, 0)
    sched.on_object_init(1, 0)
    health = [{"state": "LOCKED"}, {"state": "LOCKED"}]
    # Inside cooldown at frame 1 -> empty normally
    assert sched.choose_sam2_subset(1, [0, 1], health) == []
    # Force refresh after discontinuous relock -> bypasses cooldown immediately and clears flag!
    sched.force_next_sam(1)
    chosen = sched.choose_sam2_subset(1, [0, 1], health)
    assert 1 in chosen
    assert not sched._force_sam[1]
    assert sched.choose_sam2_subset(2, [0, 1], health) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_invalidate_mask_carry_and_true_source_fid() -> None:
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    cfg = V15Config(use_event_sam2=False, use_roma_fallback=False)
    trk = BayesSurfelV15Tracker(K, 480, 640, K_obj=1, cfg=cfg, device="cuda")
    try:
        mk = torch.zeros((480, 640), device="cuda", dtype=torch.uint8)
        mk[200:280, 280:360] = 1
        trk.t_all[0] = torch.tensor([0.05, -0.02, 0.50], device="cuda")
        trk._cache_dilated_mask_gpu(0, mk, fid=10)
        assert trk._last_sam_fid[0] == 10
        uv_before = trk._last_sam_uv[0]
        assert uv_before is not None

        # Carrying at frame 12 must NEVER refresh _last_sam_fid
        carried = trk._carry_mask_gpu(0, fid=12)
        assert carried is not None
        assert trk._last_sam_fid[0] == 10

        # Invalidating after discontinuous relock without fresh mask wipes cache completely
        trk._invalidate_mask_carry(0)
        assert trk._last_sam_fid[0] == -999
        assert trk._last_sam_uv[0] is None
        assert int(trk._last_sam_mask_dil[0].sum().item()) == 0
        assert trk._carry_mask_gpu(0, fid=13) is None
    finally:
        trk.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_post_9b_cache_uses_post_relock_pose_not_pre() -> None:
    """Verify tracker_v15.py no longer calls _cache_dilated_mask_gpu before Step 9B."""
    from pathlib import Path
    src = Path("bayessurfel_v15/tracker_v15.py").read_text(encoding="utf-8")
    idx_9b_post = src.index("9B-post.")
    idx_9c = src.index("9C. Deferred Post-Step-9B")
    idx_step7 = src.index("# 7. Clean 3-State Machine")
    # Every _cache_dilated_mask_gpu inside step() after Step 7 must sit between 9B-post and 9C!
    calls_step7_to_9b = src[idx_step7:idx_9b_post].count("_cache_dilated_mask_gpu(")
    calls_9b_post = src[idx_9b_post:idx_9c].count("_cache_dilated_mask_gpu(")
    assert calls_step7_to_9b == 0, f"Found {calls_step7_to_9b} premature cache call(s) before Step 9B!"
    assert calls_9b_post == 1
