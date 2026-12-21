"""WP-1 Gate: Exact bitset-to-CSR tile membership across occupancies 0..4096 (100 random trials each)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bayessurfel_v15.cuda_v15 import BayesSurfelV15CUDA


OCCUPANCIES = [0, 1, 7, 31, 32, 33, 127, 128, 129, 255, 256, 320, 512, 1024, 2048, 4096]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bitset_to_csr_exact_0_to_4096() -> None:
    cuda = BayesSurfelV15CUDA.get()
    K_obj, N, n_tiles = 2, 4096, 16
    n_words = (N + 31) // 32
    tile_ids_cap = 25 * N
    stream = torch.cuda.current_stream().cuda_stream
    rng = np.random.default_rng(2026)

    for occ in OCCUPANCIES:
        for trial in range(100):
            bits_np = np.zeros((K_obj, n_tiles, n_words), dtype=np.uint32)
            # Pick a hot tile and populate exact `occ` unique surfel IDs; keep a few random neighbors non-empty
            expected: dict[tuple[int, int], np.ndarray] = {}
            for m in range(K_obj):
                for tid in range(n_tiles):
                    k = occ if tid == 5 else int(rng.integers(0, min(occ, 64) + 1)) if (tid % 4 == 0) else 0
                    if k > 0:
                        ids = np.sort(rng.choice(N, size=k, replace=False)).astype(np.int32)
                        expected[(m, tid)] = ids
                        for s in ids:
                            bits_np[m, tid, s >> 5] |= np.uint32(1 << (s & 31))
                    else:
                        expected[(m, tid)] = np.empty((0,), dtype=np.int32)

            bufs = {
                "tile_bits": torch.from_numpy(bits_np.view(np.int32)).to("cuda"),
                "tile_counts": torch.zeros((K_obj, n_tiles), device="cuda", dtype=torch.int32),
                "tile_offsets": torch.zeros((K_obj, n_tiles + 1), device="cuda", dtype=torch.int32),
                "tile_ids": torch.zeros((K_obj, tile_ids_cap), device="cuda", dtype=torch.uint16),
                "tile_overflow": torch.zeros((K_obj,), device="cuda", dtype=torch.int32),
            }
            cuda.build_tile_csr_from_bits(bufs, K_obj, n_tiles, n_words, stream)
            torch.cuda.synchronize()

            assert int(bufs["tile_overflow"].max().item()) == 0
            counts = bufs["tile_counts"].cpu().numpy()
            offsets = bufs["tile_offsets"].cpu().numpy()
            ids_gpu = bufs["tile_ids"].cpu().numpy().astype(np.int32)

            for m in range(K_obj):
                running = 0
                for tid in range(n_tiles):
                    exp = expected[(m, tid)]
                    assert counts[m, tid] == len(exp), f"occ={occ} trial={trial} m={m} tid={tid}"
                    assert offsets[m, tid] == running
                    got = ids_gpu[m, running:running + len(exp)]
                    assert np.array_equal(got, exp), f"Mismatch occ={occ} trial={trial}"
                    running += len(exp)
                assert offsets[m, n_tiles] == running
