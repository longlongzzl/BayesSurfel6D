"""Batched inline GPU verifier wrapper (pre-allocated scratch, K=1..7 & arbitrary batch, WP-4)."""
from __future__ import annotations

import torch

from bayessurfel_v15.cuda_fragment import MAX_B, MAX_C, MAX_M, MAX_R, FragmentVerifyCUDA


class FragmentVerifierGPU:
    """Reusable GPU verifier with pre-allocated outputs (zero Python loops in hot path)."""

    def __init__(self, max_batch: int = 16, device: str = "cuda") -> None:
        self.device = torch.device(device)
        self.max_batch = int(max_batch)
        self.cuda = FragmentVerifyCUDA.get()
        self._alloc_outputs(self.max_batch)

    def _alloc_outputs(self, b: int) -> None:
        dev = self.device
        self.max_batch = int(b)
        self.out_D = torch.zeros((b, MAX_M, MAX_M), device=dev, dtype=torch.int32)
        self.out_m = torch.zeros((b, MAX_M), device=dev, dtype=torch.int32)
        self.out_surv = torch.zeros((b, MAX_M), device=dev, dtype=torch.uint8)
        self.out_spread = torch.zeros((b, MAX_M, MAX_M), device=dev, dtype=torch.float64)
        self.out_kappa = torch.zeros((b,), device=dev, dtype=torch.int32)
        self.out_allow = torch.zeros((b,), device=dev, dtype=torch.uint8)
        self.out_post_ok = torch.zeros((b,), device=dev, dtype=torch.uint8)
        self.out_post_worst = torch.zeros((b,), device=dev, dtype=torch.float64)

    def verify_batch(
        self,
        z_cand: torch.Tensor,
        z_obs: torch.Tensor,
        weights: torch.Tensor,
        allow_track: torch.Tensor,
        allow_occ: torch.Tensor,
        allow_abstain: torch.Tensor,
        M_arr: torch.Tensor,
        C_arr: torch.Tensor,
        R_arr: torch.Tensor,
        B_arr: torch.Tensor,
        Q_arr: torch.Tensor,
        eta_arr: torch.Tensor,
        r_arr: torch.Tensor,
        *,
        poses_T: torch.Tensor | None = None,
        corners: torch.Tensor | None = None,
        delta_arr: torch.Tensor | None = None,
        x_prop: torch.Tensor | None = None,
        y_obs: torch.Tensor | None = None,
        delta_post: torch.Tensor | None = None,
        tau: int = 16,
        sigma: int = 32,
        s_max: int = 8,
        local_max_q: int = 64,
        stream_ptr: int | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = int(z_cand.shape[0])
        if batch > self.max_batch:
            self._alloc_outputs(batch)
        assert z_cand.shape == (batch, MAX_M, MAX_C, MAX_R, MAX_B)
        assert z_obs.shape == (batch, MAX_C, MAX_R, MAX_B)
        assert weights.shape == (batch, MAX_C, MAX_R, MAX_B)

        self.cuda.launch_verify(
            batch=batch,
            z_cand=z_cand, z_obs=z_obs, weights=weights,
            allow_track=allow_track, allow_occ=allow_occ, allow_abstain=allow_abstain,
            M_arr=M_arr, C_arr=C_arr, R_arr=R_arr, B_arr=B_arr, Q_arr=Q_arr,
            poses_T=poses_T, corners=corners, eta_arr=eta_arr, r_arr=r_arr, delta_arr=delta_arr,
            x_prop=x_prop, y_obs=y_obs, delta_post=delta_post,
            out_D=self.out_D, out_m=self.out_m, out_surv=self.out_surv,
            out_spread=self.out_spread, out_kappa=self.out_kappa, out_allow=self.out_allow,
            out_post_ok=self.out_post_ok, out_post_worst=self.out_post_worst,
            tau=tau, sigma=sigma, s_max=s_max, local_max_q=local_max_q,
            stream_ptr=stream_ptr,
        )
        return {
            "D": self.out_D[:batch],
            "m": self.out_m[:batch],
            "survivor_mask": self.out_surv[:batch],
            "spread": self.out_spread[:batch],
            "kappa": self.out_kappa[:batch],
            "write_allowed": self.out_allow[:batch],
            "post_ok": self.out_post_ok[:batch],
            "post_worst": self.out_post_worst[:batch],
        }
