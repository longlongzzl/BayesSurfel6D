"""WP-4 exclusive RTX 5090 CUDA-event latency benchmark for inline FragmentVerifierGPU (K=1,3,5,7)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel_v15.cuda_fragment import MAX_B, MAX_C, MAX_M, MAX_R
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU


def bench_k(verifier: FragmentVerifierGPU, K: int, warmup: int, iters: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(42 + K)
    z_cand = torch.randint(-100, 101, (K, MAX_M, MAX_C, MAX_R, MAX_B), device="cuda", dtype=torch.int32, generator=gen)
    z_obs = torch.randint(-20, 21, (K, MAX_C, MAX_R, MAX_B), device="cuda", dtype=torch.int32, generator=gen)
    weights = torch.randint(1, 65, (K, MAX_C, MAX_R, MAX_B), device="cuda", dtype=torch.int32, generator=gen)
    allow_track = torch.ones((K, MAX_C, MAX_R, MAX_B), device="cuda", dtype=torch.uint8)
    allow_occ = torch.ones((K, MAX_C, MAX_R, MAX_B), device="cuda", dtype=torch.uint8)
    allow_abstain = torch.zeros((K, MAX_C, MAX_R, MAX_B), device="cuda", dtype=torch.uint8)
    M_arr = torch.full((K,), MAX_M, device="cuda", dtype=torch.int32)
    C_arr = torch.full((K,), MAX_C, device="cuda", dtype=torch.int32)
    R_arr = torch.full((K,), MAX_R, device="cuda", dtype=torch.int32)
    B_arr = torch.full((K,), MAX_B, device="cuda", dtype=torch.int32)
    Q_arr = torch.full((K,), 16, device="cuda", dtype=torch.int32)
    eta_arr = torch.full((K,), 256, device="cuda", dtype=torch.int32)
    r_arr = torch.full((K,), 128, device="cuda", dtype=torch.int32)
    poses_T = torch.eye(4, device="cuda", dtype=torch.float64).view(1, 1, 16).expand(K, MAX_M, 16).contiguous()
    corners = torch.randn((K, 8, 3), device="cuda", dtype=torch.float64, generator=gen) * 0.05
    delta_arr = torch.full((K,), 0.008, device="cuda", dtype=torch.float64)
    x_prop = torch.zeros((K, 3), device="cuda", dtype=torch.float64)
    y_obs = torch.tensor([[0.0, 0.0, 0.5]], device="cuda", dtype=torch.float64).expand(K, 3).contiguous()
    delta_post = torch.full((K,), 0.003, device="cuda", dtype=torch.float64)

    def _call():
        verifier.verify_batch(
            z_cand, z_obs, weights, allow_track, allow_occ, allow_abstain,
            M_arr, C_arr, R_arr, B_arr, Q_arr, eta_arr, r_arr,
            poses_T=poses_T, corners=corners, delta_arr=delta_arr,
            x_prop=x_prop, y_obs=y_obs, delta_post=delta_post,
        )

    for _ in range(warmup):
        _call()
    torch.cuda.synchronize()

    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev_s[i].record()
        _call()
        ev_e[i].record()
    torch.cuda.synchronize()
    ms = np.array([s.elapsed_time(e) for s, e in zip(ev_s, ev_e)], dtype=np.float64)
    return {
        "K": K,
        "warmup": warmup,
        "iters": iters,
        "mean_ms": round(float(ms.mean()), 4),
        "p50_ms": round(float(np.percentile(ms, 50)), 4),
        "p95_ms": round(float(np.percentile(ms, 95)), 4),
        "p99_ms": round(float(np.percentile(ms, 99)), 4),
        "max_ms": round(float(ms.max()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=1000)
    args = ap.parse_args()

    gpu_before = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], text=True
    ).strip()
    verifier = FragmentVerifierGPU(max_batch=16, device="cuda")
    results = [bench_k(verifier, K, args.warmup, args.iters) for K in (1, 3, 5, 7)]
    gpu_after = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], text=True
    ).strip()

    k3_p95 = next(r["p95_ms"] for r in results if r["K"] == 3)
    out = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip(),
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "gate_k3_p95_le_2ms": bool(k3_p95 <= 2.0),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
