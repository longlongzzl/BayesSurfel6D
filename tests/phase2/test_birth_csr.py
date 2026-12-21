"""WP-1 Gate: Full CSR birth-neighbor traversal sees surfels past legacy 128-slot cap."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bayessurfel_v15.cuda_v15 import BayesSurfelV15CUDA


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_birth_mark_sees_neighbor_past_128() -> None:
    cuda = BayesSurfelV15CUDA.get()
    K_obj, N, H, W = 1, 512, 32, 32
    tx, ty = 2, 2
    n_tiles = tx * ty
    n_words = (N + 31) // 32
    stream = torch.cuda.current_stream().cuda_stream

    # Populate 220 surfels in tile (0,0): first 200 are FAR (10 cm away), surfel #210 is EXACTLY at candidate (0,0,0.5)
    mu = torch.full((K_obj, N, 3), 0.2, device="cuda", dtype=torch.float32)
    mu[0, 210] = torch.tensor([0.0, 0.0, 0.5], device="cuda")

    bits_np = np.zeros((K_obj, n_tiles, n_words), dtype=np.uint32)
    for sid in range(220):
        bits_np[0, 0, sid >> 5] |= np.uint32(1 << (sid & 31))

    bufs = {
        "tile_bits": torch.from_numpy(bits_np.view(np.int32)).to("cuda"),
        "tile_counts": torch.zeros((K_obj, n_tiles), device="cuda", dtype=torch.int32),
        "tile_offsets": torch.zeros((K_obj, n_tiles + 1), device="cuda", dtype=torch.int32),
        "tile_ids": torch.zeros((K_obj, 25 * N), device="cuda", dtype=torch.uint16),
        "tile_overflow": torch.zeros((K_obj,), device="cuda", dtype=torch.int32),
    }
    cuda.build_tile_csr_from_bits(bufs, K_obj, n_tiles, n_words, stream)

    stride = 4
    gx_max, gy_max = W // stride, H // stride
    pts = torch.full((H, W, 3), 0.5, device="cuda", dtype=torch.float32)
    pts[..., 0] = 0.0
    pts[..., 1] = 0.0
    good_n = torch.ones((H, W), device="cuda", dtype=torch.uint8)
    r_obj = torch.full((H, W, K_obj), 0.9, device="cuda", dtype=torch.float32)
    r_occ = torch.zeros((H, W), device="cuda", dtype=torch.float32)
    alpha = torch.zeros((H, W, K_obj), device="cuda", dtype=torch.float32)
    R_all = torch.eye(3, device="cuda", dtype=torch.float32).reshape(1, 9)
    t_all = torch.zeros((1, 3), device="cuda", dtype=torch.float32)
    c_obj = torch.tensor([[0.0, 0.0, 0.5]], device="cuda", dtype=torch.float32)
    max_rad2 = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    s_metric = torch.tensor([0.01], device="cuda", dtype=torch.float32)
    cand = torch.ones((gy_max * gx_max,), device="cuda", dtype=torch.uint8)

    cuda.launch(
        cuda.k_birth_mark, ((gx_max + 15) // 16, (gy_max + 15) // 16, 1), (16, 16, 1),
        [mu, R_all, t_all, c_obj, max_rad2, s_metric, pts, good_n, r_obj, r_occ, alpha,
         bufs["tile_counts"], bufs["tile_offsets"], bufs["tile_ids"], 25 * N,
         None, None, cand, K_obj, N, H, W, tx, ty, 0, stride, gx_max, gy_max, 0.10, 2.8],
        stream,
    )
    torch.cuda.synchronize()
    # Surfel #210 is distance 0.0 < 0.78 * 0.01 m -> MUST suppress birth on ALL candidate grid cells!
    assert int(cand.sum().item()) == 0
