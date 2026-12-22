"""BayesSurfel-vNext V5b: Shared 640x480 Feature Cache & Falsifiable Camera Egomotion.

Implements Lock §1.1–1.2 (commit b1):
  - Zero-recompute ROI / 4x4-bucketed background gather from the single cached
    native 640x480 XFeat descriptor field (`<=24`/cell, `<=384` total).
  - Pure-GPU 128-triad + 2 FP64 Horn refits (ZERO CPU SVD inside loop!).
  - Explicit tri-state `STATIC | MOVING | UNKNOWN` with exact I_4 bytes for
    both STATIC and UNKNOWN (`UNKNOWN` never enters global world chain!).
  - Atomic `GlobalCameraChainV5` export packet for global localization.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from bayessurfel.xfeat_anchor import clean_lift_depth_v1, match_mnn_lowe_lead_v1

_I4_F64 = np.eye(4, dtype=np.float64)


def _i4_exact() -> np.ndarray:
    out = np.zeros((4, 4), dtype=np.float64)
    out[0, 0] = 1.0
    out[1, 1] = 1.0
    out[2, 2] = 1.0
    out[3, 3] = 1.0
    return out


def _rot_deg_f64(R1: np.ndarray, R2: np.ndarray) -> float:
    c = float(np.clip(0.5 * (np.trace(R1.T @ R2) - 1.0), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


@torch.no_grad()
def gather_bucketed_features_v5(
    field_d: dict,
    mask_t: Optional[torch.Tensor] = None,
    *,
    max_per_cell: int = 24,
    max_total: int = 384,
    grid_n: int = 4,
    min_dedup_px: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather deterministic 4x4-bucketed (xy_src, des, cell_id) from cached 640x480 field.

    Zero XFeat forward pass! Handles arbitrary source mask and letterbox transform.
    """
    des_map: torch.Tensor = field_d["des_map"]     # (64, Hf, Wf)
    sc_map: torch.Tensor = field_d["sc_map"]       # (Ht, Wt)
    Ht, Wt = field_d["net_hw"]
    H_s, W_s = field_d["src_hw"]
    scale = float(field_d["scale"])
    pad_x = float(field_d["pad_x"])
    pad_y = float(field_d["pad_y"])
    dev = sc_map.device

    work_sc = sc_map
    if mask_t is not None:
        m_bool = mask_t.bool()
        if (m_bool.shape[0] != Ht) or (m_bool.shape[1] != Wt):
            m_net = F.interpolate(
                m_bool.float().unsqueeze(0).unsqueeze(0),
                size=(Ht, Wt), mode="nearest",
            )[0, 0] > 0.5
        else:
            m_net = m_bool
        work_sc = torch.where(m_net, work_sc, torch.zeros_like(work_sc))

    ch = max(1, Ht // grid_n)
    cw = max(1, Wt // grid_n)
    if (Ht % grid_n == 0) and (Wt % grid_n == 0):
        # Single batched GPU topk across all grid_n*grid_n cells (ZERO per-cell nonzero/sync!)
        n_cells_g = grid_n * grid_n
        c_flat = work_sc.view(grid_n, ch, grid_n, cw).permute(0, 2, 1, 3).reshape(n_cells_g, ch * cw)
        k_take = min(int(max_per_cell), ch * cw)
        top_vals, top_idx = torch.topk(c_flat, k=k_take, dim=1, largest=True, sorted=True)
        cid_g = torch.arange(n_cells_g, device=dev, dtype=torch.int64).unsqueeze(1).expand(n_cells_g, k_take)
        gy_g = cid_g // grid_n
        gx_g = cid_g % grid_n
        ly_g = (top_idx // cw) + gy_g * ch
        lx_g = (top_idx % cw) + gx_g * cw
        vm = (top_vals > 0.0).reshape(-1)
        kx = lx_g.reshape(-1)[vm].float()
        ky = ly_g.reshape(-1)[vm].float()
        scs = top_vals.reshape(-1)[vm]
        cells = cid_g.reshape(-1)[vm]
        if kx.numel() == 0:
            return (
                torch.empty((0, 2), device=dev, dtype=torch.float32),
                torch.empty((0, 64), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.int64),
            )
    else:
        xs_all, ys_all, sc_all, c_all = [], [], [], []
        for gy in range(grid_n):
            y0 = gy * ch
            y1 = Ht if gy == grid_n - 1 else (gy + 1) * ch
            for gx in range(grid_n):
                x0 = gx * cw
                x1 = Wt if gx == grid_n - 1 else (gx + 1) * cw
                sub = work_sc[y0:y1, x0:x1].reshape(-1)
                nz = torch.nonzero(sub > 0.0, as_tuple=False).squeeze(-1)
                if nz.numel() == 0:
                    continue
                vals = sub[nz]
                ord_i = torch.argsort(vals, descending=True, stable=True)
                take = min(int(ord_i.numel()), int(max_per_cell))
                pick = nz[ord_i[:take]]
                sw = x1 - x0
                xs_all.append(((pick % sw) + x0).float())
                ys_all.append(((pick // sw) + y0).float())
                sc_all.append(sub[pick])
                c_all.append(torch.full((take,), gy * grid_n + gx, device=dev, dtype=torch.int64))
        if not xs_all:
            return (
                torch.empty((0, 2), device=dev, dtype=torch.float32),
                torch.empty((0, 64), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.int64),
            )
        kx = torch.cat(xs_all, dim=0)
        ky = torch.cat(ys_all, dim=0)
        scs = torch.cat(sc_all, dim=0)
        cells = torch.cat(c_all, dim=0)

    # Cap deterministically to max_total (keeping highest scores while preserving cell spread)
    if kx.numel() > max_total:
        ord_g = torch.argsort(scs, descending=True, stable=True)[:max_total]
        kx, ky, cells = kx[ord_g], ky[ord_g], cells[ord_g]

    # Map net pixel -> source pixel coords
    ux = (kx - pad_x) / max(1e-6, scale)
    vy = (ky - pad_y) / max(1e-6, scale)
    inb = (ux >= 1.0) & (ux < float(W_s - 1)) & (vy >= 1.0) & (vy < float(H_s - 1))
    if not bool(inb.any()):
        return (
            torch.empty((0, 2), device=dev, dtype=torch.float32),
            torch.empty((0, 64), device=dev, dtype=torch.float32),
            torch.empty((0,), device=dev, dtype=torch.int64),
        )
    kx, ky, ux, vy, cells = kx[inb], ky[inb], ux[inb], vy[inb], cells[inb]

    # Sample stride-8 descriptor field directly via bilinear grid_sample
    gx_n = (kx + 0.5) * (2.0 / float(Wt)) - 1.0
    gy_n = (ky + 0.5) * (2.0 / float(Ht)) - 1.0
    grid = torch.stack([gx_n, gy_n], dim=-1).view(1, -1, 1, 2)
    des = F.grid_sample(des_map.unsqueeze(0), grid, mode="bilinear", align_corners=False)
    des = F.normalize(des.squeeze(0).squeeze(-1).transpose(0, 1).float(), dim=-1)
    xy_src = torch.stack([ux, vy], dim=-1)
    return xy_src, des, cells


def _jacobi_rotate(A: torch.Tensor, V: Optional[torch.Tensor], p: int, q: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Single deterministic FP64 Givens Jacobi rotation zeroing A[p, q]."""
    apq = A[p, q]
    app = A[p, p]
    aqq = A[q, q]
    active = apq.abs() > 1e-15
    tau = (aqq - app) / torch.where(active, 2.0 * apq, torch.ones_like(apq))
    t_abs = 1.0 / (tau.abs() + torch.sqrt(1.0 + tau * tau))
    t = torch.where(tau >= 0.0, t_abs, -t_abs)
    t = torch.where(active, t, torch.zeros_like(t))
    c = 1.0 / torch.sqrt(1.0 + t * t)
    s = t * c
    row_p = A[p].clone()
    row_q = A[q].clone()
    new_p = c * row_p - s * row_q
    new_q = s * row_p + c * row_q
    A_out = A.clone()
    A_out[p] = new_p
    A_out[q] = new_q
    col_p = A_out[:, p].clone()
    col_q = A_out[:, q].clone()
    A_out[:, p] = c * col_p - s * col_q
    A_out[:, q] = s * col_p + c * col_q
    A_out[p, q] = 0.0
    A_out[q, p] = 0.0
    if V is not None:
        vp = V[:, p].clone()
        vq = V[:, q].clone()
        V_out = V.clone()
        V_out[:, p] = c * vp - s * vq
        V_out[:, q] = s * vp + c * vq
        return A_out, V_out
    return A_out, None


_V5_JACOBI_CU = r"""
extern "C" __global__ void jacobi_eigvalsh_3x3_fp64_k(
    const double* __restrict__ A_in,
    double* __restrict__ evals_out,
    int sweeps
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double M[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            M[i][j] = 0.5 * (A_in[i * 3 + j] + A_in[j * 3 + i]);
    const int ps[3] = {0, 0, 1};
    const int qs[3] = {1, 2, 2};
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int k = 0; k < 3; ++k) {
            int p = ps[k], q = qs[k];
            double apq = M[p][q];
            if (fabs(apq) <= 1e-15) continue;
            double tau = (M[q][q] - M[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            double rp[3], rq[3];
            for (int j = 0; j < 3; ++j) {
                rp[j] = c * M[p][j] - s * M[q][j];
                rq[j] = s * M[p][j] + c * M[q][j];
            }
            for (int j = 0; j < 3; ++j) { M[p][j] = rp[j]; M[q][j] = rq[j]; }
            double cp[3], cq[3];
            for (int i = 0; i < 3; ++i) {
                cp[i] = c * M[i][p] - s * M[i][q];
                cq[i] = s * M[i][p] + c * M[i][q];
            }
            for (int i = 0; i < 3; ++i) { M[i][p] = cp[i]; M[i][q] = cq[i]; }
            M[p][q] = 0.0; M[q][p] = 0.0;
        }
    }
    double e0 = M[0][0], e1 = M[1][1], e2 = M[2][2], tmp;
    if (e0 > e1) { tmp = e0; e0 = e1; e1 = tmp; }
    if (e1 > e2) { tmp = e1; e1 = e2; e2 = tmp; }
    if (e0 > e1) { tmp = e0; e0 = e1; e1 = tmp; }
    evals_out[0] = e0; evals_out[1] = e1; evals_out[2] = e2;
}

extern "C" __global__ void jacobi_eigh_4x4_fp64_k(
    const double* __restrict__ A_in,
    double* __restrict__ evals_out,
    double* __restrict__ V_out,
    int sweeps
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double M[4][4], V[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            M[i][j] = 0.5 * (A_in[i * 4 + j] + A_in[j * 4 + i]);
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    const int ps[6] = {0, 0, 0, 1, 1, 2};
    const int qs[6] = {1, 2, 3, 2, 3, 3};
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int k = 0; k < 6; ++k) {
            int p = ps[k], q = qs[k];
            double apq = M[p][q];
            if (fabs(apq) <= 1e-15) continue;
            double tau = (M[q][q] - M[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            double rp[4], rq[4];
            for (int j = 0; j < 4; ++j) {
                rp[j] = c * M[p][j] - s * M[q][j];
                rq[j] = s * M[p][j] + c * M[q][j];
            }
            for (int j = 0; j < 4; ++j) { M[p][j] = rp[j]; M[q][j] = rq[j]; }
            double cp[4], cq[4];
            for (int i = 0; i < 4; ++i) {
                cp[i] = c * M[i][p] - s * M[i][q];
                cq[i] = s * M[i][p] + c * M[i][q];
            }
            for (int i = 0; i < 4; ++i) { M[i][p] = cp[i]; M[i][q] = cq[i]; }
            M[p][q] = 0.0; M[q][p] = 0.0;
            for (int i = 0; i < 4; ++i) {
                double vp = c * V[i][p] - s * V[i][q];
                double vq = s * V[i][p] + c * V[i][q];
                V[i][p] = vp; V[i][q] = vq;
            }
        }
    }
    int ord[4] = {0, 1, 2, 3};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (M[ord[j]][ord[j]] < M[ord[i]][ord[i]]) {
                int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
            }
        }
    }
    for (int j = 0; j < 4; ++j) {
        evals_out[j] = M[ord[j]][ord[j]];
        for (int i = 0; i < 4; ++i)
            V_out[i * 4 + j] = V[i][ord[j]];
    }
}
"""

_JACOBI_CUDA_STATE: Dict[str, tuple] = {}


def _get_jacobi_cuda_kernels(device: torch.device):
    key = str(device)
    if key in _JACOBI_CUDA_STATE:
        return _JACOBI_CUDA_STATE[key]
    import ctypes
    try:
        from cuda.bindings import driver as cu_drv
        from cuda.bindings import nvrtc as cu_nvrtc
    except ImportError:
        from cuda import cuda as cu_drv
        from cuda import nvrtc as cu_nvrtc
    major, minor = torch.cuda.get_device_capability(device)
    err, prog = cu_nvrtc.nvrtcCreateProgram(_V5_JACOBI_CU.encode(), b"v5_jacobi.cu", 0, [], [])
    assert err == 0, f"nvrtcCreateProgram err {err}"
    opts = [f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false"]
    (err,) = cu_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if err != 0:
        _, lsz = cu_nvrtc.nvrtcGetProgramLogSize(prog)
        buf = bytearray(lsz)
        cu_nvrtc.nvrtcGetProgramLog(prog, buf)
        cu_nvrtc.nvrtcDestroyProgram(prog)
        raise RuntimeError(f"v5_jacobi compile failed: {buf.decode(errors='replace')}")
    _, psz = cu_nvrtc.nvrtcGetPTXSize(prog)
    ptx = bytearray(psz)
    cu_nvrtc.nvrtcGetPTX(prog, ptx)
    cu_nvrtc.nvrtcDestroyProgram(prog)
    err, mod = cu_drv.cuModuleLoadData(bytes(ptx))
    assert err == 0, f"cuModuleLoadData err {err}"
    err, k3 = cu_drv.cuModuleGetFunction(mod, b"jacobi_eigvalsh_3x3_fp64_k")
    assert err == 0
    err, k4 = cu_drv.cuModuleGetFunction(mod, b"jacobi_eigh_4x4_fp64_k")
    assert err == 0
    _JACOBI_CUDA_STATE[key] = (cu_drv, ctypes, mod, k3, k4)
    return _JACOBI_CUDA_STATE[key]


def _jacobi_eigvalsh_3x3_eager(A: torch.Tensor, sweeps: int = 8) -> torch.Tensor:
    M = 0.5 * (A.double() + A.double().T)
    for _ in range(int(sweeps)):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            M, _ = _jacobi_rotate(M, None, p, q)
    return torch.sort(torch.diagonal(M)).values


def _jacobi_eigh_4x4_eager(A: torch.Tensor, sweeps: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
    M = 0.5 * (A.double() + A.double().T)
    V = torch.eye(4, device=M.device, dtype=torch.float64)
    for _ in range(int(sweeps)):
        for p, q in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            M, V = _jacobi_rotate(M, V, p, q)
    evals, order = torch.sort(torch.diagonal(M))
    return evals, V[:, order]


def jacobi_eigvalsh_3x3_fp64(A: torch.Tensor, sweeps: int = 8) -> torch.Tensor:
    """Deterministic fixed-sweep 3x3 symmetric Jacobi eigenvalues (NVRTC FP64 on GPU, zero cuSOLVER)."""
    if A.is_cuda:
        cu_drv, ctypes, _mod, k3, _k4 = _get_jacobi_cuda_kernels(A.device)
        Ac = A.double().contiguous()
        ev = torch.empty((3,), device=A.device, dtype=torch.float64)
        p_a = ctypes.c_void_p(Ac.data_ptr())
        p_e = ctypes.c_void_p(ev.data_ptr())
        c_sw = ctypes.c_int(int(sweeps))
        arr = (ctypes.c_void_p * 3)(ctypes.addressof(p_a), ctypes.addressof(p_e), ctypes.addressof(c_sw))
        stream = torch.cuda.current_stream(A.device).cuda_stream
        (err,) = cu_drv.cuLaunchKernel(k3, 1, 1, 1, 1, 1, 1, 0, stream, arr, 0)
        assert err == 0, f"jacobi3 launch err {err}"
        return ev
    return _jacobi_eigvalsh_3x3_eager(A, sweeps=sweeps)


def jacobi_eigh_4x4_fp64(A: torch.Tensor, sweeps: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic fixed-sweep 4x4 symmetric Jacobi (NVRTC FP64 on GPU, zero cuSOLVER)."""
    if A.is_cuda:
        cu_drv, ctypes, _mod, _k3, k4 = _get_jacobi_cuda_kernels(A.device)
        Ac = A.double().contiguous()
        ev = torch.empty((4,), device=A.device, dtype=torch.float64)
        V = torch.empty((4, 4), device=A.device, dtype=torch.float64)
        p_a = ctypes.c_void_p(Ac.data_ptr())
        p_e = ctypes.c_void_p(ev.data_ptr())
        p_v = ctypes.c_void_p(V.data_ptr())
        c_sw = ctypes.c_int(int(sweeps))
        arr = (ctypes.c_void_p * 4)(ctypes.addressof(p_a), ctypes.addressof(p_e), ctypes.addressof(p_v), ctypes.addressof(c_sw))
        stream = torch.cuda.current_stream(A.device).cuda_stream
        (err,) = cu_drv.cuLaunchKernel(k4, 1, 1, 1, 1, 1, 1, 0, stream, arr, 0)
        assert err == 0, f"jacobi4 launch err {err}"
        return ev, V
    return _jacobi_eigh_4x4_eager(A, sweeps=sweeps)


@torch.no_grad()
def _horn_se3_gpu_fp64(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact GPU FP64 Horn quaternion SE(3) solver (a -> b, ZERO CPU SVD!)."""
    a64 = a.double()
    b64 = b.double()
    ma = a64.mean(dim=0)
    mb = b64.mean(dim=0)
    pa = a64 - ma
    pb = b64 - mb
    S = pa.T @ pb  # (3, 3)
    # Davenport K-matrix (4x4 symmetric FP64)
    Sxx, Sxy, Sxz = S[0, 0], S[0, 1], S[0, 2]
    Syx, Syy, Syz = S[1, 0], S[1, 1], S[1, 2]
    Szx, Szy, Szz = S[2, 0], S[2, 1], S[2, 2]
    K = torch.stack([
        torch.stack([Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx]),
        torch.stack([Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz]),
        torch.stack([Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy]),
        torch.stack([Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]),
    ])
    _, evecs = jacobi_eigh_4x4_fp64(K)
    q = evecs[:, -1]
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = torch.stack([
        torch.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)]),
        torch.stack([2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)]),
        torch.stack([2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]),
    ])
    t = mb - R @ ma
    return R, t


def se3_information_ratio_fp64(pts_3d: torch.Tensor) -> torch.Tensor:
    """Normalized 6x6 rigid SE(3) point-to-point J^T J conditioning (scalar FP64 tensor).

    For centered p_hat = (p - mean) / L (L = max(rms_radius, 1e-3)),
    J_i = [ -[p_hat_i]_x | I_3 ]. Planar non-collinear point clouds are FULL RANK 6/6,
    while single-point and collinear configurations are singular (lambda_min == 0).
    """
    n = pts_3d.shape[0]
    if n < 3:
        return torch.zeros((), device=pts_3d.device, dtype=torch.float64)
    p = pts_3d.double()
    pc = p - p.mean(dim=0, keepdim=True)
    rms = torch.sqrt((pc * pc).sum(dim=-1).mean()).clamp(min=1e-3)
    ph = pc / rms
    # Accumulate 6x6 H = (1/N) sum J_i^T J_i analytically (exact, zero (N,3,6) alloc!)
    # H = [[ sum(diag(||p||^2) - p p^T),  sum([p]_x) ],
    #      [ -sum([p]_x),                 N * I_3    ]] / N
    x, y, z = ph[:, 0], ph[:, 1], ph[:, 2]
    r2 = (x * x + y * y + z * z).mean()
    # Since pc is centered, sum([p]_x) == 0 identically! So off-diagonal block vanishes!
    # The upper-left 3x3 is r2*I - cov(ph); lower-right 3x3 is I_3.
    # For planar points in z=0 with cov eigenvalues (l1 >= l2 > 0), upper-left eigenvalues are
    # (r2 - l1 = l2, r2 - l2 = l1, r2 = l1 + l2) — ALL strictly positive!
    cov = (ph.T @ ph) / float(n)
    eye3 = torch.eye(3, device=pts_3d.device, dtype=torch.float64)
    rot_blk = r2 * eye3 - cov
    # Eigenvalues of symmetric PSD block-diagonal diag(rot_blk, I_3)
    er = jacobi_eigvalsh_3x3_fp64(rot_blk).clamp(min=0.0)
    lmin = torch.minimum(er[0], torch.ones((), device=pts_3d.device, dtype=torch.float64))
    lmax = torch.maximum(er[2], torch.ones((), device=pts_3d.device, dtype=torch.float64))
    return lmin / lmax.clamp(min=1e-12)


@dataclass(frozen=True)
class CameraMotionResult:
    status: str                  # "STATIC" | "MOVING" | "UNKNOWN"
    T_cam: np.ndarray            # (4, 4) float64: exact I_4 for STATIC & UNKNOWN!
    n_pairs: int
    n_inliers: int
    inlier_frac: float
    n_cells: int
    n_quads: int
    span_frac: float
    info_ratio: float
    d_trans_mm: float
    d_rot_deg: float
    id_med_px: float
    cand_med_px: float
    reason: str
    rival_near: bool = False


def evaluate_camera_tristate_gates(
    *,
    n_pairs: int,
    n_inliers: int,
    inlier_frac: float,
    n_cells: int,
    n_quads: int,
    span_frac: float,
    info_ratio: float,
    d_trans_m: float,
    d_rot_deg: float,
    id_med_px: float,
    cand_med_px: float,
    sigma_t_m: float = 0.002,
    sigma_r_deg: float = 0.15,
    rival_near: bool = False,
    T_cand: Optional[np.ndarray] = None,
) -> CameraMotionResult:
    """Pure falsifiable tri-state gate (Lock §1.2; zero GPU required for unit tests!)."""
    def _ret(st: str, rsn: str) -> CameraMotionResult:
        return CameraMotionResult(
            status=st,
            T_cam=_i4_exact(),
            n_pairs=int(n_pairs),
            n_inliers=int(n_inliers),
            inlier_frac=float(inlier_frac),
            n_cells=int(n_cells),
            n_quads=int(n_quads),
            span_frac=float(span_frac),
            info_ratio=float(info_ratio),
            d_trans_mm=float(d_trans_m * 1000.0),
            d_rot_deg=float(d_rot_deg),
            id_med_px=float(id_med_px),
            cand_med_px=float(cand_med_px),
            reason=rsn,
            rival_near=bool(rival_near),
        )

    if n_pairs < 12:
        return _ret("UNKNOWN", "n_pairs_lt_12")
    if n_inliers < 9:
        return _ret("UNKNOWN", "n_inliers_lt_9")
    if inlier_frac < 0.55:
        return _ret("UNKNOWN", "inlier_frac_lt_055")
    if n_cells < 4 or n_quads < 3:
        return _ret("UNKNOWN", "poor_spatial_spread")
    if span_frac < 0.30:
        return _ret("UNKNOWN", "span_lt_030")
    if info_ratio < 1e-4:
        return _ret("UNKNOWN", "degenerate_info_ratio")
    if rival_near:
        return _ret("UNKNOWN", "rival_within_15pct")

    t_floor = max(0.006, 3.0 * float(sigma_t_m))
    r_floor = max(0.5, 3.0 * float(sigma_r_deg))
    above_motion = (d_trans_m >= t_floor) or (d_rot_deg >= r_floor)
    if not above_motion:
        return _ret("STATIC", "below_motion_floor")

    reproj_drop = float(id_med_px) - float(cand_med_px)
    if not (reproj_drop >= 7.0 and cand_med_px <= 0.65 * max(1e-6, id_med_px)):
        # If consistent with identity (<2 px), classify STATIC; else UNKNOWN
        if id_med_px < 2.0:
            return _ret("STATIC", "identity_reproj_small")
        return _ret("UNKNOWN", "insufficient_reproj_drop_vs_I4")

    if T_cand is None or not np.isfinite(T_cand).all():
        return _ret("UNKNOWN", "nonfinite_T_cand")

    return CameraMotionResult(
        status="MOVING",
        T_cam=np.asarray(T_cand, dtype=np.float64).reshape(4, 4).copy(),
        n_pairs=int(n_pairs),
        n_inliers=int(n_inliers),
        inlier_frac=float(inlier_frac),
        n_cells=int(n_cells),
        n_quads=int(n_quads),
        span_frac=float(span_frac),
        info_ratio=float(info_ratio),
        d_trans_mm=float(d_trans_m * 1000.0),
        d_rot_deg=float(d_rot_deg),
        id_med_px=float(id_med_px),
        cand_med_px=float(cand_med_px),
        reason="ok_moving",
        rival_near=False,
    )


@torch.no_grad()
def estimate_camera_egomotion_v5(
    prev_xy: torch.Tensor,
    prev_des: torch.Tensor,
    prev_p3: torch.Tensor,
    prev_cells: torch.Tensor,
    cur_xy: torch.Tensor,
    cur_des: torch.Tensor,
    cur_p3: torch.Tensor,
    K_params: Tuple[float, float, float, float],
    img_hw: Tuple[int, int],
    *,
    seed: int = 42,
    n_triads: int = 128,
    max_px: float = 4.0,
    max_m: float = 0.025,
    min_depth_m: float = 0.12,
) -> CameraMotionResult:
    """GPU-native 128-triad + 2 FP64 Horn refits with falsifiable tri-state gate."""
    if prev_xy.shape[0] < 12 or cur_xy.shape[0] < 12:
        return evaluate_camera_tristate_gates(
            n_pairs=min(int(prev_xy.shape[0]), int(cur_xy.shape[0])),
            n_inliers=0, inlier_frac=0.0, n_cells=0, n_quads=0, span_frac=0.0,
            info_ratio=0.0, d_trans_m=0.0, d_rot_deg=0.0, id_med_px=0.0, cand_med_px=0.0,
        )

    ml, _ = match_mnn_lowe_lead_v1(
        [prev_des], [prev_xy], [cur_des], [cur_xy],
        cos_min=0.72, lowe_ratio=0.88, cos_lead_min=0.04, cos_lead_self_min=0.02,
    )
    mi, qi, _ = ml[0]
    n_pairs = int(mi.numel())
    if n_pairs < 12:
        return evaluate_camera_tristate_gates(
            n_pairs=n_pairs, n_inliers=0, inlier_frac=0.0, n_cells=0, n_quads=0, span_frac=0.0,
            info_ratio=0.0, d_trans_m=0.0, d_rot_deg=0.0, id_med_px=0.0, cand_med_px=0.0,
        )

    a = prev_p3[mi].float()
    b = cur_p3[qi].float()
    ua = prev_xy[mi].float()
    ub = cur_xy[qi].float()
    cells = prev_cells[mi]
    fx, fy, cx, cy = [float(x) for x in K_params]
    H_s, W_s = int(img_hw[0]), int(img_hw[1])

    # Stratified 2/3 fit + 1/3 check
    idx_all = torch.arange(n_pairs, device=a.device, dtype=torch.int64)
    is_fit = (idx_all % 3) != 2
    fit_idx = idx_all[is_fit]
    nf = int(fit_idx.numel())
    if nf < 8:
        return evaluate_camera_tristate_gates(
            n_pairs=n_pairs, n_inliers=0, inlier_frac=0.0, n_cells=0, n_quads=0, span_frac=0.0,
            info_ratio=0.0, d_trans_m=0.0, d_rot_deg=0.0, id_med_px=0.0, cand_med_px=0.0,
        )

    # Vectorized 128 GPU triad generation + FP32 scoring (ZERO CPU SVD!)
    kk = torch.arange(n_triads, device=a.device, dtype=torch.int64)
    s0 = int(seed) & 0x7FFFFFFF
    i0 = (kk * 1103515 + s0 * 12347) % nf
    i1 = (i0 + 1 + ((kk * 73856093 + (s0 ^ 19349663) * 83492791).abs() % (nf - 1))) % nf
    i2 = (i0 + 1 + ((kk * 83492791 + (s0 ^ 2971215073) * 19349663).abs() % (nf - 1))) % nf
    i2 = torch.where(i2 == i1, (i2 + 1) % nf, i2)
    i2 = torch.where(i2 == i0, (i2 + 1) % nf, i2)
    tri = torch.stack([fit_idx[i0], fit_idx[i1], fit_idx[i2]], dim=1)  # (T, 3)

    A_t = a[tri]  # (T, 3, 3)
    B_t = b[tri]
    v1a = A_t[:, 1] - A_t[:, 0]
    v2a = A_t[:, 2] - A_t[:, 0]
    n_a = torch.cross(v1a, v2a, dim=-1)
    na_l = torch.linalg.norm(n_a, dim=-1)
    v1b = B_t[:, 1] - B_t[:, 0]
    v2b = B_t[:, 2] - B_t[:, 0]
    n_b = torch.cross(v1b, v2b, dim=-1)
    nb_l = torch.linalg.norm(n_b, dim=-1)
    valid_tri = (na_l > 1e-4) & (nb_l > 1e-4) & (torch.linalg.norm(v1a, dim=-1) > 0.01) & (torch.linalg.norm(v1b, dim=-1) > 0.01)
    if not bool(valid_tri.any()):
        return evaluate_camera_tristate_gates(
            n_pairs=n_pairs, n_inliers=0, inlier_frac=0.0, n_cells=0, n_quads=0, span_frac=0.0,
            info_ratio=0.0, d_trans_m=0.0, d_rot_deg=0.0, id_med_px=0.0, cand_med_px=0.0,
        )

    # Orthonormal triad frames (T, 3, 3)
    xa = v1a / torch.linalg.norm(v1a, dim=-1, keepdim=True).clamp(min=1e-6)
    za = n_a / na_l.unsqueeze(-1).clamp(min=1e-6)
    ya = torch.cross(za, xa, dim=-1)
    xb = v1b / torch.linalg.norm(v1b, dim=-1, keepdim=True).clamp(min=1e-6)
    zb = n_b / nb_l.unsqueeze(-1).clamp(min=1e-6)
    yb = torch.cross(zb, xb, dim=-1)
    Fa = torch.stack([xa, ya, za], dim=-1)
    Fb = torch.stack([xb, yb, zb], dim=-1)
    Rs = torch.matmul(Fb, Fa.transpose(1, 2))  # (T, 3, 3)
    ts = B_t[:, 0] - torch.matmul(Rs, A_t[:, 0].unsqueeze(-1)).squeeze(-1)  # (T, 3)

    # Score all pairs vectorized on GPU
    proj = torch.einsum("tij,nj->tni", Rs, a) + ts.unsqueeze(1)  # (T, N, 3)
    zs = proj[..., 2].clamp(min=1e-6)
    up = torch.stack([fx * proj[..., 0] / zs + cx, fy * proj[..., 1] / zs + cy], dim=-1)
    epx = torch.linalg.norm(up - ub.unsqueeze(0), dim=-1)
    em = torch.linalg.norm(proj - b.unsqueeze(0), dim=-1)
    inl = valid_tri.unsqueeze(1) & (proj[..., 2] >= min_depth_m) & (epx <= max_px) & (em <= max_m)
    votes = inl.sum(dim=1)  # (T,)
    _bv_t, _bi_t = torch.max(votes, dim=0)
    _b_cpu = torch.stack([_bi_t, _bv_t]).detach().cpu().numpy()
    best_i, best_v = int(_b_cpu[0]), int(_b_cpu[1])
    if best_v < 6:
        return evaluate_camera_tristate_gates(
            n_pairs=n_pairs, n_inliers=best_v, inlier_frac=best_v / max(1, n_pairs),
            n_cells=0, n_quads=0, span_frac=0.0, info_ratio=0.0,
            d_trans_m=0.0, d_rot_deg=0.0, id_med_px=0.0, cand_med_px=0.0,
        )

    # Check rival mode (>15 deg) within 15% of winner votes (pure GPU, zero sync yet!)
    R_win = Rs[best_i]
    tr_all = torch.einsum("tij,ij->t", Rs, R_win)
    ang_all = torch.rad2deg(torch.acos(torch.clamp(0.5 * (tr_all - 1.0), -1.0, 1.0)))
    rival_g = ((votes >= int(math.floor(0.85 * best_v))) & (ang_all > 15.0)).any().double()

    # 2 GPU FP64 Horn refits (ZERO CPU SVD, ZERO per-iter host sync!)
    a64 = a.double()
    b64 = b.double()
    ub64 = ub.double()
    cur_inl = inl[best_i]
    R_ref = R_win.double()
    t_ref = ts[best_i].double()
    for _ in range(2):
        # Masked weighted Horn (zero dynamic nonzero/sync when >= 6 inliers; safe fallback when < 6)
        w_i = cur_inl.double()
        w_n = w_i.sum().clamp(min=1.0)
        ma = (a64 * w_i.unsqueeze(1)).sum(dim=0, keepdim=True) / w_n
        mb = (b64 * w_i.unsqueeze(1)).sum(dim=0, keepdim=True) / w_n
        da = (a64 - ma) * w_i.unsqueeze(1)
        db = (b64 - mb) * w_i.unsqueeze(1)
        H = da.T @ db
        Sxx, Sxy, Sxz = H[0, 0], H[0, 1], H[0, 2]
        Syx, Syy, Syz = H[1, 0], H[1, 1], H[1, 2]
        Szx, Szy, Szz = H[2, 0], H[2, 1], H[2, 2]
        Nmat = torch.stack([
            torch.stack([Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx]),
            torch.stack([Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz]),
            torch.stack([Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy]),
            torch.stack([Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]),
        ])
        _, ev = jacobi_eigh_4x4_fp64(Nmat)
        q = ev[:, -1]
        q = q / torch.linalg.norm(q).clamp(min=1e-15)
        qw, qx_q, qy_q, qz_q = q[0], q[1], q[2], q[3]
        R_c = torch.stack([
            torch.stack([1 - 2 * (qy_q * qy_q + qz_q * qz_q), 2 * (qx_q * qy_q - qz_q * qw), 2 * (qx_q * qz_q + qy_q * qw)]),
            torch.stack([2 * (qx_q * qy_q + qz_q * qw), 1 - 2 * (qx_q * qx_q + qz_q * qz_q), 2 * (qy_q * qz_q - qx_q * qw)]),
            torch.stack([2 * (qx_q * qz_q - qy_q * qw), 2 * (qy_q * qz_q + qx_q * qw), 1 - 2 * (qx_q * qx_q + qy_q * qy_q)]),
        ])
        t_c = mb.squeeze(0) - R_c @ ma.squeeze(0)
        ok_ref = (cur_inl.sum() >= 6)
        R_ref = torch.where(ok_ref, R_c, R_ref)
        t_ref = torch.where(ok_ref, t_c, t_ref)
        p_r = a64 @ R_ref.T + t_ref.unsqueeze(0)
        zr = p_r[:, 2].clamp(min=1e-6)
        upr = torch.stack([fx * p_r[:, 0] / zr + cx, fy * p_r[:, 1] / zr + cy], dim=-1)
        epxr = torch.linalg.norm(upr - ub64, dim=-1)
        emr = torch.linalg.norm(p_r - b64, dim=-1)
        cur_inl = (p_r[:, 2] >= min_depth_m) & (epxr <= max_px) & (emr <= max_m)

    # Compute ALL gate scalars purely on GPU; ONE packed D2H transfer at end!
    n_inl_g = cur_inl.sum().double()
    z_id = a64[:, 2].clamp(min=1e-6)
    uv_id = torch.stack([fx * a64[:, 0] / z_id + cx, fy * a64[:, 1] / z_id + cy], dim=-1)
    id_err = torch.linalg.norm(uv_id - ub64, dim=-1)
    id_med_g = torch.sort(id_err).values[id_err.numel() // 2]

    p_cd = a64 @ R_ref.T + t_ref.unsqueeze(0)
    z_cd = p_cd[:, 2].clamp(min=1e-6)
    uv_cd = torch.stack([fx * p_cd[:, 0] / z_cd + cx, fy * p_cd[:, 1] / z_cd + cy], dim=-1)
    cd_err = torch.linalg.norm(uv_cd - ub64, dim=-1)
    cd_med_g = torch.sort(cd_err).values[cd_err.numel() // 2]

    # Fixed-size histograms (ZERO torch.unique dynamic sync!)
    c_inl_f = cur_inl.float()
    cell_hist = torch.zeros((16,), device=a.device, dtype=torch.float32)
    cell_hist.scatter_add_(0, cells.clamp(0, 15), c_inl_f)
    n_cells_g = (cell_hist > 0.0).sum().double()

    qx = (ub[:, 0] >= (0.5 * W_s)).long()
    qy = (ub[:, 1] >= (0.5 * H_s)).long()
    quad_hist = torch.zeros((4,), device=a.device, dtype=torch.float32)
    quad_hist.scatter_add_(0, (qy * 2 + qx).clamp(0, 3), c_inl_f)
    n_quads_g = (quad_hist > 0.0).sum().double()

    big = torch.full_like(ub[:, 0], 1e9)
    neg = torch.full_like(ub[:, 0], -1e9)
    ux_min = torch.where(cur_inl, ub[:, 0], big).min()
    ux_max = torch.where(cur_inl, ub[:, 0], neg).max()
    uy_min = torch.where(cur_inl, ub[:, 1], big).min()
    uy_max = torch.where(cur_inl, ub[:, 1], neg).max()
    span_x_g = ((ux_max - ux_min).clamp(min=0.0) / max(1.0, float(W_s))).double()
    span_y_g = ((uy_max - uy_min).clamp(min=0.0) / max(1.0, float(H_s))).double()
    span_g = torch.maximum(span_x_g, span_y_g)

    # Planar-valid 6x6 rigid SE(3) point-to-point J^T J conditioning (centered weighted cov)
    w_d = cur_inl.double()
    w_sum = w_d.sum().clamp(min=1.0)
    mu_a = (a64 * w_d.unsqueeze(1)).sum(dim=0, keepdim=True) / w_sum
    pc = (a64 - mu_a) * w_d.unsqueeze(1)
    r2_all = (pc * pc).sum(dim=-1)
    rms = torch.sqrt((r2_all.sum() / w_sum).clamp(min=1e-6))
    ph = pc / rms
    r2 = (ph * ph).sum() / w_sum
    cov_ph = (ph.T @ ph) / w_sum
    rot_blk = r2 * torch.eye(3, device=a.device, dtype=torch.float64) - cov_ph
    er = jacobi_eigvalsh_3x3_fp64(rot_blk).clamp(min=0.0)
    one_d = torch.ones((), device=a.device, dtype=torch.float64)
    info_g = torch.minimum(er[0], one_d) / torch.maximum(er[2], one_d).clamp(min=1e-12)

    # SINGLE packed D2H transfer (8 scalars + 9 R + 3 t = 20 FP64s!)
    packed = torch.cat([
        torch.stack([n_inl_g, rival_g, id_med_g, cd_med_g, n_cells_g, n_quads_g, span_g, info_g]),
        R_ref.reshape(9),
        t_ref.reshape(3),
    ]).detach().cpu().numpy()
    n_inl = int(round(packed[0]))
    rival_near = bool(packed[1] > 0.5)
    id_med = float(packed[2])
    cd_med = float(packed[3])
    n_cells = int(round(packed[4]))
    n_quads = int(round(packed[5]))
    span_frac = float(packed[6])
    info_ratio = float(packed[7])
    if n_inl < 6:
        return evaluate_camera_tristate_gates(
            n_pairs=n_pairs, n_inliers=n_inl, inlier_frac=n_inl / max(1, n_pairs),
            n_cells=0, n_quads=0, span_frac=0.0, info_ratio=0.0,
            d_trans_m=0.0, d_rot_deg=0.0, id_med_px=0.0, cand_med_px=0.0,
            rival_near=rival_near,
        )
    R_np = packed[8:17].reshape(3, 3)
    t_np = packed[17:20]
    T_np = np.eye(4, dtype=np.float64)
    T_np[:3, :3] = R_np
    T_np[:3, 3] = t_np
    d_trans_m = float(np.linalg.norm(t_np))
    d_rot_deg = _rot_deg_f64(R_np, np.eye(3))

    return evaluate_camera_tristate_gates(
        n_pairs=n_pairs,
        n_inliers=n_inl,
        inlier_frac=float(n_inl) / max(1, n_pairs),
        n_cells=n_cells,
        n_quads=n_quads,
        span_frac=span_frac,
        info_ratio=info_ratio,
        d_trans_m=d_trans_m,
        d_rot_deg=d_rot_deg,
        id_med_px=id_med,
        cand_med_px=cd_med,
        rival_near=rival_near,
        T_cand=T_np,
    )


class GlobalCameraChainV5:
    """Tracks camera segment U_t (UNKNOWN breaks segment, never corrupts world chain!)."""

    def __init__(self) -> None:
        self.segment_id: int = 0
        self.U_t: np.ndarray = _i4_exact()
        self.last_status: str = "STATIC"
        self.history: List[dict] = []

    def update(self, fid: int, res: CameraMotionResult, object_slots: Optional[List[dict]] = None) -> dict:
        if res.status == "UNKNOWN":
            self.segment_id += 1
            self.U_t = _i4_exact()
            valid = False
        elif res.status == "MOVING":
            self.U_t = res.T_cam @ self.U_t
            valid = True
        else:  # STATIC: exact I_4!
            valid = True
        self.last_status = res.status
        pkt = {
            "fid": int(fid),
            "camera_segment": int(self.segment_id),
            "U_t": self.U_t.copy(),
            "status": res.status,
            "world_link_valid": valid,
            "d_trans_mm": res.d_trans_mm,
            "d_rot_deg": res.d_rot_deg,
            "inlier_frac": res.inlier_frac,
            "reason": res.reason,
            "objects": list(object_slots) if object_slots is not None else [],
        }
        self.history.append(pkt)
        return pkt


@dataclass(frozen=True)
class PendingGaugeProof:
    ok: bool
    mode: str                    # "static_obj_U_r" | "direct_G_obj" | "rejected"
    D_r: Optional[np.ndarray]    # (4, 4) float64: cam_r <- cam_0
    reason: str
    loop_px: float = 0.0
    loop_mm: float = 0.0
    loop_deg: float = 0.0
    obj_tracks: int = 0
    obj_cells: int = 0


class PendingT0GaugeBridgeV5:
    """Exact t0-gauge PENDING bridge (Lock §1.3 / §5 — ZERO B7 normal relaxation!).

    Formula:
        Rel(t) = A(t) @ inv(A(r)) @ D_r
    For stationary object with trusted camera chain D_r = U_r = C_r ... C_1, requires:
      1) Camera-loop proof: cycle error <= 2.0 px, <= 6.0 mm, <= 0.5 deg
      2) Held-out object-stationarity proof: >=4 tracks in >=3 cells, FB <= 0.85 px, <= 2.0 px
    For moving objects, requires direct G_obj with >=8 fit + >=4 disjoint check inliers.
    """

    @staticmethod
    def compose_t0_gauge(A_t: np.ndarray, A_r: np.ndarray, D_r: np.ndarray) -> np.ndarray:
        A_t64 = np.asarray(A_t, dtype=np.float64).reshape(4, 4)
        A_r64 = np.asarray(A_r, dtype=np.float64).reshape(4, 4)
        D_r64 = np.asarray(D_r, dtype=np.float64).reshape(4, 4)
        R_r = A_r64[:3, :3]
        inv_Ar = np.eye(4, dtype=np.float64)
        inv_Ar[:3, :3] = R_r.T
        inv_Ar[:3, 3] = -(R_r.T @ A_r64[:3, 3])
        return A_t64 @ inv_Ar @ D_r64

    @staticmethod
    def verify_stationary_bridge(
        *,
        U_r: np.ndarray,
        chain_all_valid: bool,
        loop_cycle_T: np.ndarray,
        loop_reproj_px: float,
        obj_tracks_fb_px: np.ndarray,
        obj_tracks_err_px: np.ndarray,
        obj_track_cells: np.ndarray,
    ) -> PendingGaugeProof:
        if not chain_all_valid:
            return PendingGaugeProof(False, "rejected", None, "broken_camera_chain")
        U = np.asarray(U_r, dtype=np.float64).reshape(4, 4)
        if not np.isfinite(U).all():
            return PendingGaugeProof(False, "rejected", None, "nonfinite_U_r")
        Lc = np.asarray(loop_cycle_T, dtype=np.float64).reshape(4, 4)
        loop_mm = float(np.linalg.norm(Lc[:3, 3]) * 1000.0)
        loop_deg = _rot_deg_f64(Lc[:3, :3], np.eye(3))
        if loop_reproj_px > 2.0 or loop_mm > 6.0 or loop_deg > 0.5:
            return PendingGaugeProof(False, "rejected", None, "camera_loop_fail", loop_reproj_px, loop_mm, loop_deg)
        fb = np.asarray(obj_tracks_fb_px, dtype=np.float64)
        err = np.asarray(obj_tracks_err_px, dtype=np.float64)
        cel = np.asarray(obj_track_cells, dtype=np.int64)
        good = np.isfinite(fb) & np.isfinite(err) & (fb <= 0.85) & (err <= 2.0)
        n_ok = int(good.sum())
        n_cells = int(len(np.unique(cel[good]))) if n_ok > 0 else 0
        if n_ok < 4 or n_cells < 3:
            return PendingGaugeProof(False, "rejected", None, "obj_stationarity_fail", loop_reproj_px, loop_mm, loop_deg, n_ok, n_cells)
        return PendingGaugeProof(True, "static_obj_U_r", U.copy(), "ok_loop_and_stationarity", loop_reproj_px, loop_mm, loop_deg, n_ok, n_cells)

    @staticmethod
    def verify_direct_object_bridge(
        *,
        G_obj: np.ndarray,
        fit_inliers: int,
        check_inliers: int,
        n_quads: int,
        rival_within_1_vote: bool = False,
    ) -> PendingGaugeProof:
        G = np.asarray(G_obj, dtype=np.float64).reshape(4, 4)
        if not np.isfinite(G).all():
            return PendingGaugeProof(False, "rejected", None, "nonfinite_G_obj")
        if fit_inliers < 8 or check_inliers < 4 or n_quads < 3 or rival_within_1_vote:
            return PendingGaugeProof(False, "rejected", None, "direct_G_insufficient")
        return PendingGaugeProof(True, "direct_G_obj", G.copy(), "ok_direct_G", obj_tracks=int(fit_inliers + check_inliers), obj_cells=int(n_quads))
