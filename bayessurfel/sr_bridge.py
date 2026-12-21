"""Science Robotics (SR) Closed-Loop Perception Bridge for BayesSurfel-6D v2."""
from __future__ import annotations
from dataclasses import dataclass
import time
import torch

from .cuda_kernels import FusedBayesSurfelCUDA
from .async_semantics import AsyncSemanticStream
from .layered_em import estimate_bg_halo_stats
from .lie import apply_object_centric_twist, so3_log
from .surfel_pool import EpistemicSurfelPool, rgb_to_lab_approx


@dataclass
class SRPerceptionOutput:
    frame_idx: int
    R_cam_obj: list[torch.Tensor]
    t_cam_obj: list[torch.Tensor]
    Sigma_xi: list[torch.Tensor]
    states: list[str]
    trigger_compliant_grasp: list[bool]
    trigger_wrist_nbv_scan: list[bool]
    nbv_dir_cam: list[list[float]]
    unseen_hemisphere_ratio: list[float]
    relocalized: list[bool]
    timing_ms: dict[str, float]


class BayesSurfelSRBridge:
    """Production-grade zero-shot 6D perception engine for Science Robotics manipulation loops."""

    def __init__(
        self,
        num_objects: int = 1,
        H: int = 480,
        W: int = 640,
        max_surfels: int = 4096,
        async_every_n: int = 9,
        use_dinov2: bool = False,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.K_obj = int(num_objects)
        self.H, self.W = int(H), int(W)
        self.N = int(max_surfels)
        self.async_every_n = int(async_every_n)

        self.cuda_engine = FusedBayesSurfelCUDA()
        self.sem_stream = AsyncSemanticStream(device=self.device)
        self.pools = [EpistemicSurfelPool(max_surfels=self.N, device=self.device) for _ in range(self.K_obj)]
        self.bufs = self.cuda_engine.alloc_workspace(self.K_obj, self.N, self.H, self.W, device=str(self.device))

        self.rgb_buf = torch.zeros((self.H, self.W, 3), device=self.device, dtype=torch.float32)
        self.depth_buf = torch.zeros((self.H, self.W), device=self.device, dtype=torch.float32)
        self.mu_buf = torch.zeros((self.K_obj, self.N, 3), device=self.device, dtype=torch.float32)
        self.n_buf = torch.zeros((self.K_obj, self.N, 3), device=self.device, dtype=torch.float32)
        self.scale_buf = torch.zeros((self.K_obj, self.N, 2), device=self.device, dtype=torch.float32)
        self.area_buf = torch.zeros((self.K_obj, self.N), device=self.device, dtype=torch.float32)
        self.tau_buf = torch.zeros((self.K_obj, self.N), device=self.device, dtype=torch.float32)
        self.lo_buf = torch.zeros((self.K_obj, self.N), device=self.device, dtype=torch.float32)
        self.act_buf = torch.zeros((self.K_obj, self.N), device=self.device, dtype=torch.uint8)
        self.R_buf = torch.zeros((self.K_obj, 9), device=self.device, dtype=torch.float32)
        self.t_buf = torch.zeros((self.K_obj, 3), device=self.device, dtype=torch.float32)
        self.c_buf = torch.zeros((self.K_obj, 3), device=self.device, dtype=torch.float32)
        self.gam_buf = torch.ones((self.K_obj,), device=self.device, dtype=torch.float32)
        self.hist_buf = torch.zeros((self.K_obj, 2048), device=self.device, dtype=torch.float32)
        self.bg_hist = torch.full((16, 256), 1.0 / 2048.0, device=self.device, dtype=torch.float32)
        self.bg_z_med = torch.full((16,), 0.80, device=self.device, dtype=torch.float32)
        self.bg_z_std = torch.full((16,), 0.08, device=self.device, dtype=torch.float32)

        self.graph: torch.cuda.CUDAGraph | None = None
        self.K_params: tuple[float, float, float, float] = (433.0, 433.0, 320.0, 240.0)
        self.K_mat: torch.Tensor | None = None
        self.frame_idx = 0
        self.states = ["INIT"] * self.K_obj
        self.prev_vel = [torch.zeros(6, device=self.device) for _ in range(self.K_obj)]
        self.pose_history: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}

    def _sync_pools_to_packed(self) -> None:
        for m, p in enumerate(self.pools):
            self.mu_buf[m].copy_(p.mu)
            self.n_buf[m].copy_(p.n)
            self.scale_buf[m].copy_(p.scale)
            self.area_buf[m].copy_(p.area)
            self.tau_buf[m].copy_(p.tau)
            self.lo_buf[m].copy_(p.log_odds)
            self.act_buf[m].copy_(p.active.to(torch.uint8))
            self.R_buf[m].copy_(p.R.reshape(9))
            self.t_buf[m].copy_(p.t)
            self.c_buf[m].copy_(p.centroid_obj)
            self.gam_buf[m] = float(p.depth_reliability)
            self.hist_buf[m].copy_(p.hist.reshape(2048))

    def initialize(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        masks: list[torch.Tensor],
        K: torch.Tensor,
    ) -> list[int]:
        self.K_mat = K.to(self.device, dtype=torch.float32)
        self.K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        self.rgb_buf.copy_(rgb)
        self.depth_buf.copy_(depth)
        union_fg = torch.zeros((self.H, self.W), device=self.device, dtype=torch.bool)
        counts = []
        for m in range(self.K_obj):
            c = self.pools[m].initialize_from_rgbd_mask(self.rgb_buf, self.depth_buf, masks[m], self.K_mat)
            counts.append(c)
            union_fg |= masks[m]
            self.states[m] = "TRACKING" if c > 0 else "LOST"
            self.prev_vel[m].zero_()

        bg = estimate_bg_halo_stats(rgb_to_lab_approx(self.rgb_buf), self.depth_buf, (self.depth_buf > 0.05) & (self.depth_buf < 4.0), union_fg)
        self.bg_hist.copy_(bg["grid_hist"].reshape(16, 256))
        self.bg_z_med.copy_(bg["z_med"].reshape(16))
        self.bg_z_std.copy_(bg["z_std"].reshape(16))
        self._sync_pools_to_packed()

        self.frame_idx = 0
        self.pose_history[0] = [(p.R.clone(), p.t.clone()) for p in self.pools]
        for m in range(self.K_obj):
            self.sem_stream.lift_object_crop_sync(self.pools[m], self.rgb_buf, masks[m], self.K_mat)

        R_sav, t_sav = self.R_buf.clone(), self.t_buf.clone()
        for _ in range(3):
            self.cuda_engine.run_fused_frame(
                self.rgb_buf, self.depth_buf, self.mu_buf, self.n_buf, self.scale_buf, self.area_buf,
                self.tau_buf, self.lo_buf, self.act_buf, self.R_buf, self.t_buf, self.c_buf,
                self.gam_buf, self.hist_buf, self.bg_hist, self.bg_z_med, self.bg_z_std,
                self.bufs, self.K_params, n_iters=8,
            )
        torch.cuda.synchronize()
        self.R_buf.copy_(R_sav); self.t_buf.copy_(t_sav)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.cuda_engine.run_fused_frame(
                self.rgb_buf, self.depth_buf, self.mu_buf, self.n_buf, self.scale_buf, self.area_buf,
                self.tau_buf, self.lo_buf, self.act_buf, self.R_buf, self.t_buf, self.c_buf,
                self.gam_buf, self.hist_buf, self.bg_hist, self.bg_z_med, self.bg_z_std,
                self.bufs, self.K_params, n_iters=8,
            )
        torch.cuda.synchronize()
        self.R_buf.copy_(R_sav); self.t_buf.copy_(t_sav)
        return counts

    @torch.no_grad()
    def step(self, rgb_host_or_gpu: torch.Tensor, depth_host_or_gpu: torch.Tensor, run_lifecycle: bool = True) -> SRPerceptionOutput:
        self.frame_idx += 1
        t_start = time.perf_counter()

        self.rgb_buf.copy_(rgb_host_or_gpu, non_blocking=True)
        self.depth_buf.copy_(depth_host_or_gpu, non_blocking=True)
        Rs_prev = [p.R.clone() for p in self.pools]
        ts_prev = [p.t.clone() for p in self.pools]
        self._sync_pools_to_packed()
        t_after_copy = time.perf_counter()

        ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        self.graph.replay()
        ev1.record()
        torch.cuda.synchronize()
        solver_ms = ev0.elapsed_time(ev1)

        gH_cpu = self.bufs["gH"].cpu()
        reloc_flags = [False] * self.K_obj
        bg_z = float(self.bg_z_med.median().item())

        for m in range(self.K_obj):
            inliers = float(gH_cpu[m, 27].item())
            fg_m = self.bufs["alpha"][..., m] > 0.5
            occ_frac = float((self.bufs["r_occ"][fg_m] > 0.5).float().mean().item()) if fg_m.any() else 1.0
            sup_m = float((((self.bufs["r_obj"][..., m] > 0.35).float() * fg_m.float()).sum() / fg_m.float().sum().clamp(min=1.0)).item())

            if inliers < 14 or occ_frac > 0.80:
                self.states[m] = "OCCLUDED_COASTING"
                excl = torch.zeros((self.H, self.W), device=self.device, dtype=torch.bool)
                for j in range(self.K_obj):
                    if j != m and self.states[j] == "TRACKING":
                        excl |= (self.bufs["r_obj"][..., j] > 0.30)
                ok_rel, R_rel, t_rel, _ = self.sem_stream.relocalize_object(
                    self.pools[m], self.rgb_buf, self.depth_buf, self.K_mat, bg_z_approx=bg_z, exclude_mask=excl
                )
                if ok_rel:
                    self.pools[m].R = R_rel
                    self.pools[m].t = t_rel
                    self.R_buf[m].copy_(R_rel.reshape(9))
                    self.t_buf[m].copy_(t_rel)
                    self.graph.replay()
                    self.graph.replay()
                    torch.cuda.synchronize()
                    if float(self.bufs["gH"][m, 27].item()) >= 18:
                        self.pools[m].R = self.R_buf[m].view(3, 3).clone()
                        self.pools[m].t = self.t_buf[m].clone()
                        self.states[m] = "TRACKING"
                        reloc_flags[m] = True
                if not reloc_flags[m]:
                    c_cam = Rs_prev[m] @ self.pools[m].centroid_obj + ts_prev[m]
                    Rm, tm = apply_object_centric_twist(Rs_prev[m], ts_prev[m], c_cam, 0.70 * self.prev_vel[m])
                    self.pools[m].R, self.pools[m].t = Rm, tm
                    self.pools[m].Sigma_xi = self.pools[m].Sigma_xi * 2.0
            else:
                self.states[m] = "TRACKING"
                self.pools[m].R = self.R_buf[m].view(3, 3).clone()
                self.pools[m].t = self.t_buf[m].clone()
                Hm = torch.zeros((6, 6), device=self.device, dtype=torch.float64)
                p = 6
                for r in range(6):
                    for c in range(r, 6):
                        v = float(gH_cpu[m, p].item()); p += 1
                        Hm[r, c] = v; Hm[c, r] = v
                I6 = torch.eye(6, device=self.device, dtype=torch.float64)
                Sm = (2.5 * torch.linalg.solve(Hm + 1e-2 * I6, I6)).float()
                self.pools[m].Sigma_xi = 0.5 * (Sm + Sm.T) + torch.diag(torch.tensor([2e-5, 2e-5, 2e-5, 1e-7, 1e-7, 1e-7], device=self.device))

            c_prev = Rs_prev[m] @ self.pools[m].centroid_obj + ts_prev[m]
            dR = self.pools[m].R @ Rs_prev[m].T
            vel = torch.cat([so3_log(dR), self.pools[m].t - (dR @ (ts_prev[m] - c_prev) + c_prev)])
            self.prev_vel[m] = 0.5 * self.prev_vel[m] + 0.5 * vel if self.states[m] == "TRACKING" else 0.8 * self.prev_vel[m]

            if run_lifecycle and self.states[m] == "TRACKING" and occ_frac < 0.35:
                self.pools[m].lifecycle_update(
                    self.rgb_buf, self.depth_buf, self.K_mat,
                    self.bufs["r_obj"][..., m], self.bufs["r_occ"], self.bufs["alpha"][..., m],
                    unocc_support=sup_m, bg_z_approx=bg_z,
                )

        t_after_life = time.perf_counter()
        self.pose_history[self.frame_idx] = [(p.R.clone(), p.t.clone()) for p in self.pools]
        if len(self.pose_history) > 30:
            del self.pose_history[min(self.pose_history.keys())]
        self.sem_stream.harvest_and_lift(self.pools, self.pose_history, self.K_mat)
        if self.frame_idx % self.async_every_n == 0:
            self.sem_stream.submit_async_frame(self.frame_idx, self.rgb_buf)

        t_end = time.perf_counter()
        reps = [p.sr_epistemic_report() for p in self.pools]
        return SRPerceptionOutput(
            frame_idx=self.frame_idx,
            R_cam_obj=[p.R.clone() for p in self.pools],
            t_cam_obj=[p.t.clone() for p in self.pools],
            Sigma_xi=[p.Sigma_xi.clone() for p in self.pools],
            states=list(self.states),
            trigger_compliant_grasp=[bool(r["trigger_compliant_grasp"]) for r in reps],
            trigger_wrist_nbv_scan=[bool(r["trigger_wrist_nbv_scan"]) for r in reps],
            nbv_dir_cam=[r["nbv_dir_cam"] for r in reps],
            unseen_hemisphere_ratio=[float(r["unseen_hemisphere_ratio"]) for r in reps],
            relocalized=reloc_flags,
            timing_ms={
                "h2d_pack_ms": (t_after_copy - t_start) * 1000.0,
                "cuda_graph_solver_ms": solver_ms,
                "lifecycle_ms": (t_after_life - t_after_copy) * 1000.0 - solver_ms,
                "total_e2e_ms": (t_end - t_start) * 1000.0,
            },
        )

    @torch.no_grad()
    def export_metric_surfel_cloud(self, obj_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = self.pools[obj_idx]
        idx = torch.nonzero(p.active & (~p.is_prior), as_tuple=False).squeeze(-1)
        return p.mu[idx].clone(), p.n[idx].clone(), torch.sqrt(1.0 / p.tau[idx].clamp(min=1.0))
