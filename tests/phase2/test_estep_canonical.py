"""WP-1 Gate: Chunked 2-pass E-step determinism & global-zmin exactness across occupancies > 128."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bayessurfel_v15.cuda_v15 import BayesSurfelV15CUDA


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_estep_chunked_global_zmin_and_determinism() -> None:
    cuda = BayesSurfelV15CUDA.get()
    K_obj, N, H, W = 1, 4096, 16, 16
    tx, ty = 1, 1
    n_tiles = 1
    n_words = (N + 31) // 32
    stream = torch.cuda.current_stream().cuda_stream

    # Place 320 surfels overlapping pixel (8, 8); make surfel #250 strictly CLOSER (0.45 m vs 0.65 m)
    # so any 128-slot truncation or per-chunk local-zmin bug would produce the wrong depth!
    cnt = 320
    proj = np.zeros((K_obj, N, 8), dtype=np.float32)
    bits_np = np.zeros((K_obj, n_tiles, n_words), dtype=np.uint32)
    sids = np.linspace(0, 4095, cnt, dtype=np.int32)
    sids[250] = 3500  # ensure > 128th position
    sids = np.sort(np.unique(sids))
    cnt = len(sids)
    for k, sid in enumerate(sids):
        proj[0, sid, 0] = 8.0
        proj[0, sid, 1] = 8.0
        proj[0, sid, 2] = 0.45 if k == 250 else 0.65
        proj[0, sid, 3] = 0.5
        proj[0, sid, 4] = 0.0
        proj[0, sid, 5] = 0.5
        proj[0, sid, 6] = 0.08 if k == 250 else 0.01
        proj[0, sid, 7] = 6.0
        bits_np[0, 0, sid >> 5] |= np.uint32(1 << (sid & 31))

    bufs = {
        "tile_bits": torch.from_numpy(bits_np.view(np.int32)).to("cuda"),
        "tile_counts": torch.zeros((K_obj, n_tiles), device="cuda", dtype=torch.int32),
        "tile_offsets": torch.zeros((K_obj, n_tiles + 1), device="cuda", dtype=torch.int32),
        "tile_ids": torch.zeros((K_obj, 25 * N), device="cuda", dtype=torch.uint16),
        "tile_overflow": torch.zeros((K_obj,), device="cuda", dtype=torch.int32),
    }
    cuda.build_tile_csr_from_bits(bufs, K_obj, n_tiles, n_words, stream)

    lab = torch.full((H, W, 3), 50.0, device="cuda", dtype=torch.float32)
    depth = torch.full((H, W), 0.45, device="cuda", dtype=torch.float32)
    proj_t = torch.from_numpy(proj).to("cuda")
    hist_obj = torch.full((K_obj, 2048), 1.0 / 2048.0, device="cuda", dtype=torch.float32)
    bg_hist = torch.full((16, 256), 1.0 / 256.0, device="cuda", dtype=torch.float32)
    bg_z_med = torch.full((16,), 1.5, device="cuda", dtype=torch.float32)
    bg_z_std = torch.full((16,), 0.25, device="cuda", dtype=torch.float32)
    gammas = torch.ones((K_obj,), device="cuda", dtype=torch.float32)
    r_obj = torch.zeros((H, W, K_obj), device="cuda", dtype=torch.float32)
    r_occ = torch.zeros((H, W), device="cuda", dtype=torch.float32)
    alpha = torch.zeros((H, W, K_obj), device="cuda", dtype=torch.float32)

    def run_estep():
        cuda.launch(
            cuda.k_estep, (tx, ty, 1), (16, 16, 1),
            [lab, depth, proj_t, hist_obj, bg_hist, bg_z_med, bg_z_std, gammas,
             bufs["tile_counts"], bufs["tile_offsets"], bufs["tile_ids"], 25 * N,
             r_obj, r_occ, alpha, K_obj, N, H, W, tx, ty, 0.10, 0.05, 4.0, 0.10, 4.0],
            stream,
        )
        torch.cuda.synchronize()
        return r_obj.cpu().numpy().copy(), r_occ.cpu().numpy().copy(), alpha.cpu().numpy().copy()

    ro1, rc1, a1 = run_estep()
    for _ in range(10):
        ro2, rc2, a2 = run_estep()
        assert np.array_equal(ro1, ro2)
        assert np.array_equal(rc1, rc2)
        assert np.array_equal(a1, a2)

    # Pixel (8,8) has depth 0.45 m, matching the closer surfel in chunk #2 -> high r_obj & alpha!
    assert float(a1[8, 8, 0]) > 0.95
    assert float(ro1[8, 8, 0]) > 0.50
