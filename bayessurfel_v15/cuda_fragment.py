"""Exact Blackwell sm_120 NVRTC CUDA kernel for inline BayesSurfel-6D verification (WP-4).

Implements exact INT32 quarter-mm tick arithmetic (tau=16, sigma=32, s_max=8, local_max_q=64),
fixed-capacity denominator 8192 (zero-padded C<=4, R<=2, B<=32, Q<=16, M<=4),
piecewise-linear signed-depth breakpoints, per-rep descending savings, consistent cluster rep
F_c(j) = min_r F_cr(j), global budget DP V_c(q), exact double-precision 8-corner OBB patch spread,
exact == boundary semantics for S_eta / kappa_B(delta) / eta + 2r < kappa_B(delta),
and optional delta_post staging check.

Compiled with --fmad=false (no --use_fast_math) for strict IEEE-754 parity with WP-3 CPU reference.
"""
from __future__ import annotations

import ctypes
import torch

try:
    from cuda.bindings import driver as cu_drv
    from cuda.bindings import nvrtc as cu_nvrtc
except ImportError:
    from cuda import cuda as cu_drv
    from cuda import nvrtc as cu_nvrtc


MAX_M = 4
MAX_C = 4
MAX_R = 2
MAX_B = 32
MAX_Q = 16


_FRAGMENT_CUDA_SRC = r"""
#define MAX_M 4
#define MAX_C 4
#define MAX_R 2
#define MAX_B 32
#define MAX_Q 16
#define INT32_INF 2147483647

__device__ __forceinline__ int block_loss_dev(
    int z_h, int z_obs, int s, int tau, int sigma, int local_max_q
) {
    int d = z_h - (z_obs + s);
    int fq = 0;
    int pq = 0;
    if (local_max_q % sigma == 0) {
        int slope = local_max_q / sigma;
        int fraw = (-d - tau) * slope;
        fq = (fraw < 0) ? 0 : ((fraw > local_max_q) ? local_max_q : fraw);
        int praw = (d - tau) * slope;
        pq = (praw < 0) ? 0 : ((praw > local_max_q) ? local_max_q : praw);
    } else {
        double scale = (double)local_max_q / (double)sigma;
        int fraw = (int)rint((double)(-d - tau) * scale);
        fq = (fraw < 0) ? 0 : ((fraw > local_max_q) ? local_max_q : fraw);
        int praw = (int)rint((double)(d - tau) * scale);
        pq = (praw < 0) ? 0 : ((praw > local_max_q) ? local_max_q : praw);
    }
    int tot = fq + pq;
    return (tot > local_max_q) ? local_max_q : tot;
}

__device__ __forceinline__ int exact_block_min_diff_dev(
    int z_h, int z_g, int z_obs, int tau, int sigma, int s_max, int local_max_q
) {
    int dh = z_h - z_obs;
    int dg = z_g - z_obs;
    int ts = tau + sigma;
    int cands[10];
    cands[0] = -s_max;
    cands[1] =  s_max;
    cands[2] = dh - tau;
    cands[3] = dh + tau;
    cands[4] = dh - ts;
    cands[5] = dh + ts;
    cands[6] = dg - tau;
    cands[7] = dg + tau;
    cands[8] = dg - ts;
    cands[9] = dg + ts;

    int best = INT32_INF;
    for (int i = 0; i < 10; ++i) {
        int s = cands[i];
        if (s < -s_max) s = -s_max;
        if (s >  s_max) s =  s_max;
        int lh = block_loss_dev(z_h, z_obs, s, tau, sigma, local_max_q);
        int lg = block_loss_dev(z_g, z_obs, s, tau, sigma, local_max_q);
        int diff = lh - lg;
        if (diff < best) best = diff;
    }
    return best;
}

__device__ __forceinline__ double inv_transform_dist_sq(
    const double* __restrict__ Th, const double* __restrict__ Tg,
    double cx, double cy, double cz
) {
    // Match CPU fragment_spread.py exact operation order: t_inv = -R^T @ t; p = R^T @ c + t_inv
    double thix = -(Th[0] * Th[3] + Th[4] * Th[7] + Th[8]  * Th[11]);
    double thiy = -(Th[1] * Th[3] + Th[5] * Th[7] + Th[9]  * Th[11]);
    double thiz = -(Th[2] * Th[3] + Th[6] * Th[7] + Th[10] * Th[11]);
    double phx = (Th[0] * cx + Th[4] * cy + Th[8]  * cz) + thix;
    double phy = (Th[1] * cx + Th[5] * cy + Th[9]  * cz) + thiy;
    double phz = (Th[2] * cx + Th[6] * cy + Th[10] * cz) + thiz;

    double tgix = -(Tg[0] * Tg[3] + Tg[4] * Tg[7] + Tg[8]  * Tg[11]);
    double tgiy = -(Tg[1] * Tg[3] + Tg[5] * Tg[7] + Tg[9]  * Tg[11]);
    double tgiz = -(Tg[2] * Tg[3] + Tg[6] * Tg[7] + Tg[10] * Tg[11]);
    double pgx = (Tg[0] * cx + Tg[4] * cy + Tg[8]  * cz) + tgix;
    double pgy = (Tg[1] * cx + Tg[5] * cy + Tg[9]  * cz) + tgiy;
    double pgz = (Tg[2] * cx + Tg[6] * cy + Tg[10] * cz) + tgiz;

    double ex = phx - pgx, ey = phy - pgy, ez = phz - pgz;
    return ex * ex + ey * ey + ez * ez;
}

// One warp (32 threads) per verification instance `inst` in [0, batch).
// Threads 0..15 handle ordered pairs (g, h) = (tid / 4, tid % 4) with g < M, h < M, g != h.
extern "C" __global__ void v15_fragment_verify_kernel(
    const int* __restrict__ z_cand,          // (batch, M, C, R, B)
    const int* __restrict__ z_obs,           // (batch, C, R, B)
    const int* __restrict__ weights,         // (batch, C, R, B)
    const unsigned char* __restrict__ allow_track,   // (batch, C, R, B)
    const unsigned char* __restrict__ allow_occ,     // (batch, C, R, B)
    const unsigned char* __restrict__ allow_abstain, // (batch, C, R, B)
    const int* __restrict__ M_arr,           // (batch,) active hypotheses 1..4
    const int* __restrict__ C_arr,           // (batch,) active clusters 1..4
    const int* __restrict__ R_arr,           // (batch,) active reps 1..2
    const int* __restrict__ B_arr,           // (batch,) active blocks 1..32
    const int* __restrict__ Q_arr,           // (batch,) occlusion budget 0..16
    const double* __restrict__ poses_T,      // (batch, M, 16) row-major SE(3)
    const double* __restrict__ corners,      // (batch, 8, 3) OBB corners
    const int* __restrict__ eta_arr,         // (batch,) integer margin threshold
    const int* __restrict__ r_arr,           // (batch,) integer perturbation radius
    const double* __restrict__ delta_arr,    // (batch,) patch spread threshold (m)
    const double* __restrict__ x_prop,       // (batch, 3) optional proposed point (nullptr to skip)
    const double* __restrict__ y_obs,        // (batch, 3) optional observed point (nullptr to skip)
    const double* __restrict__ delta_post,   // (batch,) optional post-update gate (m)
    int* __restrict__ out_D,                 // (batch, M, M) int32
    int* __restrict__ out_m,                 // (batch, M) int32
    unsigned char* __restrict__ out_surv,    // (batch, M) uint8 (1 if m_h <= eta)
    double* __restrict__ out_spread,         // (batch, M, M) float64
    int* __restrict__ out_kappa,             // (batch,) int32 (INT32_INF = +inf)
    unsigned char* __restrict__ out_allow,   // (batch,) uint8 (1 if eta + 2r < kappa)
    unsigned char* __restrict__ out_post_ok, // (batch,) uint8
    double* __restrict__ out_post_worst,     // (batch,) float64
    int batch, int tau, int sigma, int s_max, int local_max_q,
    int has_geometry, int has_post
) {
    int inst = blockIdx.x;
    int tid = threadIdx.x; // 0..31 (one warp!)
    if (inst >= batch) return;

    int M_i = M_arr[inst];
    int C_i = C_arr[inst];
    int R_i = R_arr[inst];
    int B_i = B_arr[inst];
    int Q_i = Q_arr[inst];

    __shared__ int s_D[MAX_M * MAX_M];
    __shared__ int s_m[MAX_M];
    __shared__ unsigned char s_surv[MAX_M];
    __shared__ double s_spread[MAX_M * MAX_M];

    if (tid < MAX_M * MAX_M) {
        s_D[tid] = 0;
        s_spread[tid] = 0.0;
    }
    __syncwarp();

    int g = tid >> 2;
    int h = tid & 3;
    if (g < M_i && h < M_i && g != h) {
        long long crb_base = (long long)inst * (MAX_C * MAX_R * MAX_B);
        long long dp_prev[MAX_Q + 1];
        long long dp_cur[MAX_Q + 1];
        int active_clusters = 0;

        for (int q = 0; q <= Q_i; ++q) dp_prev[q] = 0LL;

        for (int c = 0; c < C_i; ++c) {
            long long f_c[MAX_Q + 1];
            int active_reps = 0;

            for (int r = 0; r < R_i; ++r) {
                long long rep_off = crb_base + (long long)(c * MAX_R + r) * MAX_B;
                long long wsum = 0LL;
                for (int b = 0; b < B_i; ++b) {
                    wsum += (long long)weights[rep_off + b];
                }
                if (wsum == 0LL) continue;

                long long base_sum = 0LL;
                long long sav[MAX_B];
                int n_sav = 0;
                for (int b = 0; b < B_i; ++b) {
                    long long wb = (long long)weights[rep_off + b];
                    if (wb == 0LL) continue;
                    unsigned char at = allow_track[rep_off + b];
                    unsigned char ao = allow_occ[rep_off + b];
                    unsigned char aa = allow_abstain[rep_off + b];
                    long long b0 = 0LL;
                    if (at) {
                        long long zh_idx = ((long long)(inst * MAX_M + h) * MAX_C + c) * (MAX_R * MAX_B) + r * MAX_B + b;
                        long long zg_idx = ((long long)(inst * MAX_M + g) * MAX_C + c) * (MAX_R * MAX_B) + r * MAX_B + b;
                        int dt_i = exact_block_min_diff_dev(
                            z_cand[zh_idx], z_cand[zg_idx], z_obs[rep_off + b],
                            tau, sigma, s_max, local_max_q
                        );
                        long long dt = wb * (long long)dt_i;
                        b0 = aa ? ((dt < 0LL) ? dt : 0LL) : dt;
                    }
                    base_sum += b0;
                    if (ao && b0 > 0LL) {
                        sav[n_sav++] = b0;
                    }
                }

                // Insertion sort descending on savings (n_sav <= 32, register-local, exact!)
                for (int i = 1; i < n_sav; ++i) {
                    long long key = sav[i];
                    int j = i - 1;
                    while (j >= 0 && sav[j] < key) {
                        sav[j + 1] = sav[j];
                        --j;
                    }
                    sav[j + 1] = key;
                }

                long long acc = 0LL;
                for (int j = 0; j <= Q_i; ++j) {
                    if (j > 0 && (j - 1) < n_sav) acc += sav[j - 1];
                    long long val = base_sum - acc;
                    if (active_reps == 0 || val < f_c[j]) f_c[j] = val;
                }
                ++active_reps;
            }

            if (active_reps == 0) continue;

            if (active_clusters == 0) {
                long long run_min = f_c[0];
                dp_prev[0] = run_min;
                for (int q = 1; q <= Q_i; ++q) {
                    if (f_c[q] < run_min) run_min = f_c[q];
                    dp_prev[q] = run_min;
                }
            } else {
                for (int q = 0; q <= Q_i; ++q) {
                    long long best = dp_prev[0] + f_c[q];
                    for (int k = 1; k <= q; ++k) {
                        long long cand = dp_prev[k] + f_c[q - k];
                        if (cand < best) best = cand;
                    }
                    dp_cur[q] = best;
                }
                for (int q = 0; q <= Q_i; ++q) dp_prev[q] = dp_cur[q];
            }
            ++active_clusters;
        }
        s_D[g * MAX_M + h] = (active_clusters > 0) ? (int)dp_prev[Q_i] : 0;
    }

    // Parallel exact double-precision 8-corner OBB spread for upper-triangular pairs (h < g)
    if (has_geometry && g < M_i && h < M_i && h < g) {
        const double* Th = poses_T + ((long long)inst * MAX_M + h) * 16;
        const double* Tg = poses_T + ((long long)inst * MAX_M + g) * 16;
        const double* cr = corners + (long long)inst * 24;
        double max_d2 = 0.0;
        for (int k = 0; k < 8; ++k) {
            double d2 = inv_transform_dist_sq(Th, Tg, cr[k * 3 + 0], cr[k * 3 + 1], cr[k * 3 + 2]);
            if (d2 > max_d2) max_d2 = d2;
        }
        double sp = sqrt(max_d2);
        s_spread[h * MAX_M + g] = sp;
        s_spread[g * MAX_M + h] = sp;
    }
    __syncwarp();

    // Write D, spread, m, survivor_mask, kappa, write_allowed, and optional delta_post
    if (tid < MAX_M * MAX_M) {
        int r = tid >> 2;
        int c = tid & 3;
        out_D[(long long)inst * (MAX_M * MAX_M) + tid] = (r < M_i && c < M_i) ? s_D[tid] : 0;
        if (has_geometry) {
            out_spread[(long long)inst * (MAX_M * MAX_M) + tid] = (r < M_i && c < M_i) ? s_spread[tid] : 0.0;
        }
    }
    if (tid == 0) {
        int eta_i = eta_arr[inst];
        int r_i = r_arr[inst];
        for (int hh = 0; hh < MAX_M; ++hh) {
            if (hh < M_i) {
                int mx = s_D[0 * MAX_M + hh];
                for (int gg = 1; gg < M_i; ++gg) {
                    int v = s_D[gg * MAX_M + hh];
                    if (v > mx) mx = v;
                }
                s_m[hh] = mx;
                s_surv[hh] = (mx <= eta_i) ? 1 : 0;
            } else {
                s_m[hh] = 0;
                s_surv[hh] = 0;
            }
            out_m[(long long)inst * MAX_M + hh] = s_m[hh];
            out_surv[(long long)inst * MAX_M + hh] = s_surv[hh];
        }

        if (has_geometry) {
            double delta = delta_arr[inst];
            int kappa = INT32_INF;
            for (int hh = 0; hh < M_i; ++hh) {
                for (int gg = hh + 1; gg < M_i; ++gg) {
                    if (s_spread[hh * MAX_M + gg] > delta) {
                        int cand = (s_m[hh] > s_m[gg]) ? s_m[hh] : s_m[gg];
                        if (cand < kappa) kappa = cand;
                    }
                }
            }
            out_kappa[inst] = kappa;
            if (kappa == INT32_INF) {
                out_allow[inst] = 1;
            } else {
                long long lhs = (long long)eta_i + 2LL * (long long)r_i;
                out_allow[inst] = (lhs < (long long)kappa) ? 1 : 0;
            }
        } else {
            out_kappa[inst] = INT32_INF;
            out_allow[inst] = 1;
        }

        if (has_post && x_prop != nullptr && y_obs != nullptr && delta_post != nullptr) {
            double xp0 = x_prop[(long long)inst * 3 + 0];
            double xp1 = x_prop[(long long)inst * 3 + 1];
            double xp2 = x_prop[(long long)inst * 3 + 2];
            double yo0 = y_obs[(long long)inst * 3 + 0];
            double yo1 = y_obs[(long long)inst * 3 + 1];
            double yo2 = y_obs[(long long)inst * 3 + 2];
            double worst = 0.0;
            int n_s = 0;
            for (int hh = 0; hh < M_i; ++hh) {
                if (!s_surv[hh]) continue;
                const double* Th = poses_T + ((long long)inst * MAX_M + hh) * 16;
                double dx = yo0 - Th[3], dy = yo1 - Th[7], dz = yo2 - Th[11];
                double px = Th[0] * dx + Th[4] * dy + Th[8]  * dz;
                double py = Th[1] * dx + Th[5] * dy + Th[9]  * dz;
                double pz = Th[2] * dx + Th[6] * dy + Th[10] * dz;
                double ex = xp0 - px, ey = xp1 - py, ez = xp2 - pz;
                double dist = sqrt(ex * ex + ey * ey + ez * ez);
                if (n_s == 0 || dist > worst) worst = dist;
                ++n_s;
            }
            if (n_s == 0) {
                out_post_ok[inst] = 0;
                out_post_worst[inst] = 1e30;
            } else {
                out_post_ok[inst] = (worst <= delta_post[inst]) ? 1 : 0;
                out_post_worst[inst] = worst;
            }
        }
    }
}
"""


class FragmentVerifyCUDA:
    """Compiled NVRTC kernel for exact inline BayesSurfel-6D verification."""
    _inst: "FragmentVerifyCUDA | None" = None

    @classmethod
    def get(cls) -> "FragmentVerifyCUDA":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self) -> None:
        torch.zeros(1, device="cuda")
        maj, min_ = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=compute_{maj}{min_}"
        err, prog = cu_nvrtc.nvrtcCreateProgram(_FRAGMENT_CUDA_SRC.encode(), b"bayessurfel_fragment_v15.cu", 0, [], [])
        assert err == 0, f"nvrtcCreateProgram err {err}"
        opts = [arch.encode(), b"--fmad=false"]
        (err,) = cu_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != 0:
            _, log_sz = cu_nvrtc.nvrtcGetProgramLogSize(prog)
            buf = b" " * log_sz
            cu_nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(f"FragmentVerifyCUDA compile error:\n{buf.decode()}")
        _, ptx_sz = cu_nvrtc.nvrtcGetPTXSize(prog)
        ptx = b" " * ptx_sz
        cu_nvrtc.nvrtcGetPTX(prog, ptx)
        cu_nvrtc.nvrtcDestroyProgram(prog)

        err, self.mod = cu_drv.cuModuleLoadData(ptx)
        assert err == 0, f"cuModuleLoadData err {err}"
        _, self.k_verify = cu_drv.cuModuleGetFunction(self.mod, b"v15_fragment_verify_kernel")

    def launch_verify(
        self,
        batch: int,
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
        poses_T: torch.Tensor | None,
        corners: torch.Tensor | None,
        eta_arr: torch.Tensor,
        r_arr: torch.Tensor,
        delta_arr: torch.Tensor | None,
        x_prop: torch.Tensor | None,
        y_obs: torch.Tensor | None,
        delta_post: torch.Tensor | None,
        out_D: torch.Tensor,
        out_m: torch.Tensor,
        out_surv: torch.Tensor,
        out_spread: torch.Tensor,
        out_kappa: torch.Tensor,
        out_allow: torch.Tensor,
        out_post_ok: torch.Tensor,
        out_post_worst: torch.Tensor,
        *,
        tau: int = 16,
        sigma: int = 32,
        s_max: int = 8,
        local_max_q: int = 64,
        stream_ptr: int | None = None,
    ) -> None:
        if stream_ptr is None:
            stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        has_geom = int(poses_T is not None and corners is not None and delta_arr is not None)
        has_post = int(has_geom and x_prop is not None and y_obs is not None and delta_post is not None)
        args = [
            z_cand, z_obs, weights, allow_track, allow_occ, allow_abstain,
            M_arr, C_arr, R_arr, B_arr, Q_arr,
            poses_T, corners, eta_arr, r_arr, delta_arr,
            x_prop, y_obs, delta_post,
            out_D, out_m, out_surv, out_spread, out_kappa, out_allow, out_post_ok, out_post_worst,
            int(batch), int(tau), int(sigma), int(s_max), int(local_max_q),
            has_geom, has_post,
        ]
        c_args = [
            ctypes.c_uint64(0) if a is None
            else ctypes.c_uint64(a.data_ptr()) if isinstance(a, torch.Tensor)
            else ctypes.c_int(a)
            for a in args
        ]
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(x) for x in c_args])
        (err,) = cu_drv.cuLaunchKernel(
            self.k_verify, int(batch), 1, 1, 32, 1, 1, 0, stream_ptr, ptrs, 0
        )
        assert err == 0, f"cuLaunchKernel err {err}"
