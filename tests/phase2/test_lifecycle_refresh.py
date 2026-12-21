"""WP-1 Gate: _refresh_estep_for_lifecycle uses unified CSR binning cleanly and deterministically."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lifecycle_refresh_unified_csr() -> None:
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    cfg = V15Config(use_event_sam2=False, use_roma_fallback=False)
    trk = BayesSurfelV15Tracker(K, 480, 640, K_obj=1, cfg=cfg, device="cuda")
    try:
        # Activate 500 deterministic surfels in front of camera
        n = 500
        xs = torch.linspace(-0.08, 0.08, n, device="cuda")
        trk.mu[0, :n, 0] = xs
        trk.mu[0, :n, 1] = 0.0
        trk.mu[0, :n, 2] = 0.0
        trk.n_obj[0, :n] = torch.tensor([0.0, 0.0, -1.0], device="cuda")
        trk.scale[0, :n] = 0.008
        trk.area[0, :n] = 6.4e-5
        trk.log_odds[0, :n] = 2.0
        trk.active[0, :n] = 1
        trk.R_all[0] = torch.eye(3, device="cuda").reshape(9)
        trk.t_all[0] = torch.tensor([0.0, 0.0, 0.50], device="cuda")
        trk.gammas[0] = 1.0
        d_t = torch.full((480, 640), 0.50, device="cuda", dtype=torch.float32)
        trk.bufs["lab"].fill_(50.0)

        trk._refresh_estep_for_lifecycle(d_t)
        torch.cuda.synchronize()
        assert int(trk.bufs["tile_overflow"].max().item()) == 0
        total_csr = int(trk.bufs["tile_offsets"][0, -1].item())
        assert total_csr == int(trk.bufs["tile_counts"][0].sum().item())
        assert total_csr > 0

        r1 = trk.bufs["r_obj"].cpu().numpy().copy()
        a1 = trk.bufs["alpha"].cpu().numpy().copy()
        trk._refresh_estep_for_lifecycle(d_t)
        torch.cuda.synchronize()
        assert np.array_equal(r1, trk.bufs["r_obj"].cpu().numpy())
        assert np.array_equal(a1, trk.bufs["alpha"].cpu().numpy())
    finally:
        trk.close()
