"""Hand-written Fused Blackwell (sm_120) CUDA C++ Kernels for BayesSurfel-6D v2,
JIT-compiled via CUDA 12.8 NVRTC (cuda.bindings.nvrtc + cuda.bindings.driver) and
100% compatible with torch.cuda.CUDAGraph() (zero host-device sync inside solver!).

Includes:
1. fused_prep_rgbd_kernel: Single-pass RGB->Lab + 3x3 edge-preserving depth filter + normals + edges
2. project_and_bin_surfels_kernel: Projects KxN surfels + builds fixed-capacity 16x16 tile lists
3. fused_tile_estep_kernel: Shared-memory 16x16 tile Mip-EWA Hill Opacity (m=6) + O(K) Z-sort
   + Layered-EM posterior responsibilities (r_obj, r_occ, alpha)
4. fused_surfel_mstep_kernel: Per-surfel Rusinkiewicz O(theta^3) Symmetric-Normal Epistemic residual,
   6-DoF Jacobian, and warp-shuffled g(6) + H(21) block reduction
5. fused_se3_cholesky_step_kernel: Single-warp in-kernel 6x6 Cholesky + Schur symmetry damping +
   object-centric Rodrigues so3_exp pose update (zero CPU-GPU sync!)
"""
from __future__ import annotations
import ctypes
import math
import torch
from cuda.bindings import driver as cu_drv
from cuda.bindings import nvrtc as cu_nvrtc

MAX_TILE_SURFELS = 128  # Fixed per-tile surfel capacity per object (shared-memory resident & CUDA-Graph safe!)

CUDA_SRC = r"""
extern "C" {

// =========================================================================
// Kernel 1: Fused RGB->Lab + 3x3 Edge-Preserving Depth + Normals + Edges
// =========================================================================
__global__ void fused_prep_rgbd_kernel(
    const float* __restrict__ rgb,      // (H, W, 3) [0,1]
    const float* __restrict__ depth,    // (H, W) meters
    float* __restrict__ out_lab,        // (H, W, 3)
    float* __restrict__ out_pts,        // (H, W, 3)
    float* __restrict__ out_norm,       // (H, W, 3)
    unsigned char* __restrict__ out_good_n, // (H, W)
    int H, int W, float fx, float fy, float cx, float cy, float fly_thresh
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    int idx3 = idx * 3;

    // 1. RGB -> CIE Lab approx
    float r = fminf(fmaxf(rgb[idx3 + 0], 0.0f), 1.0f);
    float g = fminf(fmaxf(rgb[idx3 + 1], 0.0f), 1.0f);
    float b = fminf(fmaxf(rgb[idx3 + 2], 0.0f), 1.0f);
    r = (r <= 0.04045f) ? (r / 12.92f) : powf((r + 0.055f) / 1.055f, 2.4f);
    g = (g <= 0.04045f) ? (g / 12.92f) : powf((g + 0.055f) / 1.055f, 2.4f);
    b = (b <= 0.04045f) ? (b / 12.92f) : powf((b + 0.055f) / 1.055f, 2.4f);
    float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f;
    float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b);
    float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f;
    auto flab = [](float t) -> float {
        return (t > 0.00885645f) ? cbrtf(fmaxf(t, 1e-8f)) : (7.787037f * t + 0.137931f);
    };
    float fx_l = flab(X), fy_l = flab(Y), fz_l = flab(Z);
    out_lab[idx3 + 0] = 116.0f * fy_l - 16.0f;
    out_lab[idx3 + 1] = 500.0f * (fx_l - fy_l);
    out_lab[idx3 + 2] = 200.0f * (fy_l - fz_l);

    // 2. Depth backprojection + edge-preserving 3x3 smoothed normals
    float zc = depth[idx];
    bool valid = (zc > 0.05f && zc < 4.0f);
    float px = valid ? ((float)x - cx) * zc / fx : 0.0f;
    float py = valid ? ((float)y - cy) * zc / fy : 0.0f;
    out_pts[idx3 + 0] = px;
    out_pts[idx3 + 1] = py;
    out_pts[idx3 + 2] = valid ? zc : 0.0f;

    if (!valid || x == 0 || x == W - 1 || y == 0 || y == H - 1) {
        out_norm[idx3 + 0] = 0.0f; out_norm[idx3 + 1] = 0.0f; out_norm[idx3 + 2] = -1.0f;
        out_good_n[idx] = 0;
        return;
    }

    float zl = depth[y * W + (x - 1)], zr = depth[y * W + (x + 1)];
    float zu = depth[(y - 1) * W + x], zd = depth[(y + 1) * W + x];
    float dz = fmaxf(0.5f * fabsf(zr - zl), 0.5f * fabsf(zd - zu));
    float scaled_fly = fmaxf(0.008f, fly_thresh * fmaxf(0.5f, zc / 0.5f));
    if (dz >= scaled_fly || zl <= 0.05f || zr <= 0.05f || zu <= 0.05f || zd <= 0.05f) {
        out_norm[idx3 + 0] = 0.0f; out_norm[idx3 + 1] = 0.0f; out_norm[idx3 + 2] = -1.0f;
        out_good_n[idx] = 0;
        return;
    }

    // 3x3 bilateral helper for 4 cardinal neighbors
    auto smooth_z = [&](int xx, int yy) -> float {
        float z0 = depth[yy * W + xx];
        float acc = 0.0f, wacc = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = min(H - 1, max(0, yy + dy));
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = min(W - 1, max(0, xx + dx));
                float zn = depth[ny * W + nx];
                if (zn > 0.05f && zn < 4.0f) {
                    float diff = zn - z0;
                    float w = expf(-diff * diff / (2.0f * 0.008f * 0.008f));
                    acc += w * zn;
                    wacc += w;
                }
            }
        }
        return (wacc > 1e-4f) ? (acc / wacc) : z0;
    };
    float z_l = smooth_z(x - 1, y), z_r = smooth_z(x + 1, y);
    float z_u = smooth_z(x, y - 1), z_d = smooth_z(x, y + 1);
    float dpx_x = ((float)(x + 1) - cx) * z_r / fx - ((float)(x - 1) - cx) * z_l / fx;
    float dpx_y = ((float)y - cy) * (z_r - z_l) / fy;
    float dpx_z = z_r - z_l;
    float dpy_x = ((float)x - cx) * (z_d - z_u) / fx;
    float dpy_y = ((float)(y + 1) - cy) * z_d / fy - ((float)(y - 1) - cy) * z_u / fy;
    float dpy_z = z_d - z_u;

    // n = dpy x dpx
    float nx = dpy_y * dpx_z - dpy_z * dpx_y;
    float ny = dpy_z * dpx_x - dpy_x * dpx_z;
    float nz = dpy_x * dpx_y - dpy_y * dpx_x;
    float nlen = sqrtf(nx * nx + ny * ny + nz * nz);
    if (nlen < 1e-7f) {
        out_norm[idx3 + 0] = 0.0f; out_norm[idx3 + 1] = 0.0f; out_norm[idx3 + 2] = -1.0f;
        out_good_n[idx] = 0;
        return;
    }
    nx /= nlen; ny /= nlen; nz /= nlen;
    if (nx * px + ny * py + nz * zc > 0.0f) { nx = -nx; ny = -ny; nz = -nz; }
    out_norm[idx3 + 0] = nx;
    out_norm[idx3 + 1] = ny;
    out_norm[idx3 + 2] = nz;
    out_good_n[idx] = 1;
}

// =========================================================================
// Kernel 2: Project KxN Surfels & Bin into Fixed-Capacity 16x16 Tiles
// =========================================================================
__global__ void project_and_bin_surfels_kernel(
    const float* __restrict__ mu,       // (K, N, 3)
    const float* __restrict__ n_obj,    // (K, N, 3)
    const float* __restrict__ scale,    // (K, N, 2)
    const float* __restrict__ area,     // (K, N)
    const float* __restrict__ log_odds, // (K, N)
    const unsigned char* __restrict__ active, // (K, N)
    const float* __restrict__ R_all,    // (K, 9)
    const float* __restrict__ t_all,    // (K, 3)
    float* __restrict__ proj_buf,       // (K, N, 8): u, v, Z, A00, A01, A11, pref, rad
    int* __restrict__ tile_counts,      // (K, nTiles)
    int* __restrict__ tile_lists,       // (K, nTiles, MAX_TILE_SURFELS)
    int K_obj, int N, int H, int W, int tiles_x, int tiles_y,
    float fx, float fy, float cx, float cy, float eps_n, float ewa_eps
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= K_obj || i >= N) return;
    int kn = m * N + i;
    if (!active[kn]) {
        proj_buf[kn * 8 + 6] = 0.0f;
        return;
    }

    const float* R = R_all + m * 9;
    const float* t = t_all + m * 3;
    float mx = mu[kn * 3 + 0], my = mu[kn * 3 + 1], mz = mu[kn * 3 + 2];
    float qx = R[0] * mx + R[1] * my + R[2] * mz + t[0];
    float qy = R[3] * mx + R[4] * my + R[5] * mz + t[1];
    float qz = R[6] * mx + R[7] * my + R[8] * mz + t[2];
    if (qz < 0.08f) {
        proj_buf[kn * 8 + 6] = 0.0f;
        return;
    }

    float nox = n_obj[kn * 3 + 0], noy = n_obj[kn * 3 + 1], noz = n_obj[kn * 3 + 2];
    float ncx = R[0] * nox + R[1] * noy + R[2] * noz;
    float ncy = R[3] * nox + R[4] * noy + R[5] * noz;
    float ncz = R[6] * nox + R[7] * noy + R[8] * noz;
    float inv_qn = rsqrtf(qx * qx + qy * qy + qz * qz + 1e-10f);
    float ndotv = (ncx * qx + ncy * qy + ncz * qz) * inv_qn;
    float w_limb = 1.0f / (1.0f + expf(12.0f * (ndotv - 0.1f)));
    if (w_limb < 0.02f) {
        proj_buf[kn * 8 + 6] = 0.0f;
        return;
    }

    float invZ = 1.0f / qz;
    float u = fx * qx * invZ + cx;
    float v = fy * qy * invZ + cy;

    // Isotropic tangent disc covariance: S_cam = s^2 (I - n n^T) + eps_n^2 n n^T
    float s_rad = scale[kn * 2 + 0];
    float s2 = s_rad * s_rad;
    float diff_s = eps_n * eps_n - s2;
    float c00 = s2 + diff_s * ncx * ncx, c01 = diff_s * ncx * ncy, c02 = diff_s * ncx * ncz;
    float c11 = s2 + diff_s * ncy * ncy, c12 = diff_s * ncy * ncz;
    float c22 = s2 + diff_s * ncz * ncz;

    float j00 = fx * invZ, j02 = -fx * qx * invZ * invZ;
    float j11 = fy * invZ, j12 = -fy * qy * invZ * invZ;
    // S_2d = J_pi S_cam J_pi^T + ewa_eps * I
    float s00 = j00 * (j00 * c00 + j02 * c02) + j02 * (j00 * c02 + j02 * c22) + ewa_eps;
    float s01 = j00 * (j11 * c01 + j12 * c02) + j02 * (j11 * c12 + j12 * c22);
    float s11 = j11 * (j11 * c11 + j12 * c12) + j12 * (j11 * c12 + j12 * c22) + ewa_eps;
    float det = fmaxf(s00 * s11 - s01 * s01, 1e-6f);
    float inv_det = 1.0f / det;
    float A00 = s11 * inv_det, A01 = -s01 * inv_det, A11 = s00 * inv_det;

    float beta = 1.0f / (1.0f + expf(-log_odds[kn]));
    float cos_fore = sqrtf(ndotv * ndotv + 0.04f);
    float area_proj = area[kn] * (fx * fy * invZ * invZ) * cos_fore;
    float pref = beta * w_limb * area_proj / (6.2831853f * sqrtf(det));

    float tr = s00 + s11;
    float disc = sqrtf(fmaxf((s00 - s11) * (s00 - s11) + 4.0f * s01 * s01, 0.0f));
    float rad = fminf(48.0f, fmaxf(2.0f, 3.5f * sqrtf(0.5f * (tr + disc))));

    proj_buf[kn * 8 + 0] = u;
    proj_buf[kn * 8 + 1] = v;
    proj_buf[kn * 8 + 2] = qz;
    proj_buf[kn * 8 + 3] = A00;
    proj_buf[kn * 8 + 4] = A01;
    proj_buf[kn * 8 + 5] = A11;
    proj_buf[kn * 8 + 6] = pref;
    proj_buf[kn * 8 + 7] = rad;

    int tx0 = max(0, (int)floorf((u - rad) / 16.0f));
    int tx1 = min(tiles_x - 1, (int)floorf((u + rad) / 16.0f));
    int ty0 = max(0, (int)floorf((v - rad) / 16.0f));
    int ty1 = min(tiles_y - 1, (int)floorf((v + rad) / 16.0f));
    int nTiles = tiles_x * tiles_y;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            int tid = ty * tiles_x + tx;
            int slot = atomicAdd(&tile_counts[m * nTiles + tid], 1);
            if (slot < 128) {
                tile_lists[(m * nTiles + tid) * 128 + slot] = i;
            }
        }
    }
}

// =========================================================================
// Kernel 3: Fused 16x16 Shared-Memory Tile E-Step (Hill Opacity + Layered-EM)
// =========================================================================
__global__ void fused_tile_estep_kernel(
    const float* __restrict__ lab,          // (H, W, 3)
    const float* __restrict__ depth,        // (H, W)
    const float* __restrict__ proj_buf,     // (K, N, 8)
    const float* __restrict__ hist_obj,     // (K, 2048) 8x16x16 Lab histograms
    const float* __restrict__ bg_hist,      // (16, 256) 4x4 grid of 4x8x8 Lab histograms
    const float* __restrict__ bg_z_med,     // (16,)
    const float* __restrict__ bg_z_std,     // (16,)
    const float* __restrict__ gammas,       // (K,) depth reliability
    const int* __restrict__ tile_counts,    // (K, nTiles)
    const int* __restrict__ tile_lists,     // (K, nTiles, 128)
    float* __restrict__ out_r_obj,          // (H, W, K)
    float* __restrict__ out_r_occ,          // (H, W)
    float* __restrict__ out_alpha,          // (H, W, K)
    int K_obj, int N, int H, int W, int tiles_x, int tiles_y, float eta_occ
) {
    __shared__ float s_u[128], s_v[128], s_z[128], s_A00[128], s_A01[128], s_A11[128], s_pref[128];
    int tx = blockIdx.x, ty = blockIdx.y;
    int x = tx * 16 + threadIdx.x;
    int y = ty * 16 + threadIdx.y;
    int ltid = threadIdx.y * 16 + threadIdx.x;
    int tid = ty * tiles_x + tx;
    int nTiles = tiles_x * tiles_y;
    bool in_im = (x < W && y < H);
    int pix = y * W + x;

    float L_val = 50.0f, a_val = 0.0f, b_val = 0.0f, z_p = 0.0f;
    bool vz = false;
    if (in_im) {
        L_val = lab[pix * 3 + 0];
        a_val = lab[pix * 3 + 1];
        b_val = lab[pix * 3 + 2];
        z_p = depth[pix];
        vz = (z_p > 0.05f && z_p < 4.0f);
    }

    // Per-object local registers (supports up to K=5 in registers!)
    float alpha_k[5] = {0, 0, 0, 0, 0};
    float z_hat_k[5] = {10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    float P_k[5] = {1e-9f, 1e-9f, 1e-9f, 1e-9f, 1e-9f};

    int Lf = min(7, max(0, (int)(fminf(fmaxf(L_val, 0.0f), 99.9f) * 0.08f)));
    int af = min(15, max(0, (int)((fminf(fmaxf(a_val, -100.0f), 99.9f) + 100.0f) * 0.08f)));
    int bf = min(15, max(0, (int)((fminf(fmaxf(b_val, -100.0f), 99.9f) + 100.0f) * 0.08f)));
    int fine_bin = Lf * 256 + af * 16 + bf;

    float px_f = (float)x, py_f = (float)y;

    for (int m = 0; m < K_obj; ++m) {
        int cnt = min(128, tile_counts[m * nTiles + tid]);
        if (cnt == 0) continue;
        if (ltid < cnt) {
            int sid = tile_lists[(m * nTiles + tid) * 128 + ltid];
            const float* pb = proj_buf + (m * N + sid) * 8;
            s_u[ltid] = pb[0]; s_v[ltid] = pb[1]; s_z[ltid] = pb[2];
            s_A00[ltid] = pb[3]; s_A01[ltid] = pb[4]; s_A11[ltid] = pb[5];
            s_pref[ltid] = pb[6];
        }
        __syncthreads();

        if (in_im) {
            float tau = 0.0f;
            float zmin = 1e4f;
            // Pass 1: accumulate tau & find zmin over active surfels
            for (int j = 0; j < cnt; ++j) {
                float dx = px_f - s_u[j];
                float dy = py_f - s_v[j];
                float m2 = dx * (s_A00[j] * dx + s_A01[j] * dy) + dy * (s_A01[j] * dx + s_A11[j] * dy);
                if (m2 < 12.25f) {
                    float rho = s_pref[j] * expf(-0.5f * m2);
                    tau += rho;
                    if (rho > 1e-3f && s_z[j] < zmin) zmin = s_z[j];
                }
            }
            // Hill Optical Opacity (m=6, lin_warmup=0.02): exact alpha(0)=0, alpha(0.5)=0.5!
            float t2 = tau * tau;
            float t6 = t2 * t2 * t2;
            float half6 = 0.015625f;
            float hill = t6 / (t6 + half6);
            float ramp = 1.0f - expf(-1.386294f * tau);
            float am = 0.98f * hill + 0.02f * ramp;
            alpha_k[m] = am;

            if (am > 1e-4f && zmin < 100.0f) {
                // Pass 2: soft-min-Z blend
                float wsum = 0.0f, zsum = 0.0f;
                for (int j = 0; j < cnt; ++j) {
                    float dx = px_f - s_u[j];
                    float dy = py_f - s_v[j];
                    float m2 = dx * (s_A00[j] * dx + s_A01[j] * dy) + dy * (s_A01[j] * dx + s_A11[j] * dy);
                    if (m2 < 12.25f) {
                        float rho = s_pref[j] * expf(-0.5f * m2);
                        if (rho > 1e-3f) {
                            float w = rho * expf(-120.0f * fminf(0.25f, fmaxf(0.0f, s_z[j] - zmin)));
                            wsum += w;
                            zsum += w * s_z[j];
                        }
                    }
                }
                float zh = (wsum > 1e-7f) ? (zsum / wsum) : zmin;
                z_hat_k[m] = zh;

                float p_col = fmaxf(1e-6f, hist_obj[m * 2048 + fine_bin]);
                float gm = gammas[m];
                if (gm >= 0.05f && vz) {
                    float sig = fminf(0.03f, fmaxf(0.004f, 0.006f * z_p * z_p + 0.004f));
                    float vt = (sig * sig) / gm;
                    float dz = zh - z_p;
                    float pz = rsqrtf(6.2831853f * vt) * expf(-0.5f * fminf(40.0f, dz * dz / vt)) + 1e-4f;
                    P_k[m] = fmaxf(1e-9f, p_col * pz);
                } else {
                    P_k[m] = p_col;
                }
            }
        }
        __syncthreads();
    }

    if (!in_im) return;

    // Background likelihood from 4x4 grid
    int iy = min(3, (y * 4) / max(1, H));
    int ix = min(3, (x * 4) / max(1, W));
    int cell = iy * 4 + ix;
    int Lc = Lf >> 1, ac = af >> 1, bc = bf >> 1;
    float p_bg_col = fmaxf(1e-6f, bg_hist[cell * 256 + Lc * 64 + ac * 8 + bc]);
    float g_max = 0.0f;
    for (int m = 0; m < K_obj; ++m) g_max = fmaxf(g_max, gammas[m]);
    float p_bg_z = 1.0f;
    if (g_max >= 0.05f && vz) {
        float zm = bg_z_med[cell], zs = bg_z_std[cell];
        float vt = (zs * zs) / g_max;
        float dz = z_p - zm;
        p_bg_z = fmaxf(1e-5f, 0.85f * rsqrtf(6.2831853f * vt) * expf(-0.5f * fminf(40.0f, dz * dz / vt)) + 0.075f);
    }
    float p_bg = fmaxf(1e-9f, p_bg_col * p_bg_z);

    // O(K) in-register insertion sort on active layers (K <= 5)
    int ord[5] = {0, 1, 2, 3, 4};
    float zkey[5];
    for (int m = 0; m < K_obj; ++m) zkey[m] = (alpha_k[m] > 1e-4f) ? z_hat_k[m] : 1e3f;
    for (int a = 1; a < K_obj; ++a) {
        int km = ord[a];
        float zk = zkey[km];
        int b = a - 1;
        while (b >= 0 && zkey[ord[b]] > zk) {
            ord[b + 1] = ord[b];
            --b;
        }
        ord[b + 1] = km;
    }

    float T_front = 1.0f;
    float tilde_a[5] = {0, 0, 0, 0, 0};
    float L_scene = 0.0f;
    for (int idx_o = 0; idx_o < K_obj; ++idx_o) {
        int m = ord[idx_o];
        float ta = alpha_k[m] * T_front;
        tilde_a[m] = ta;
        L_scene += ta * P_k[m];
        T_front *= (1.0f - alpha_k[m]);
    }
    L_scene += T_front * p_bg;

    // Occluder likelihood with fixed normalizer
    float z_min_all = fminf(4.0f, fmaxf(0.10f, zkey[ord[0]]));
    float occ_gate = 1.0f / (1.0f + expf(-150.0f * ((z_min_all - 0.018f) - z_p)));
    float p_occ_z = vz ? (2.0f * occ_gate + 0.05f) : 1.0f;
    float p_occ = fmaxf(1e-9f, (1.0f / 2048.0f) * p_occ_z);
    float L_p = fmaxf(1e-12f, (1.0f - eta_occ) * L_scene + eta_occ * p_occ);

    out_r_occ[pix] = (eta_occ * p_occ) / L_p;
    for (int m = 0; m < K_obj; ++m) {
        out_r_obj[pix * K_obj + m] = ((1.0f - eta_occ) * tilde_a[m] * P_k[m]) / L_p;
        out_alpha[pix * K_obj + m] = alpha_k[m];
    }
}

// =========================================================================
// Kernel 4: Fused Surfel-Decorrelated Symmetric-Normal Epistemic M-Step
//           Warp-Shuffled + Shared-Memory 6-vector g & 21-float H Reduction
// =========================================================================
__global__ void fused_surfel_mstep_kernel(
    const float* __restrict__ mu,       // (K, N, 3)
    const float* __restrict__ n_obj,    // (K, N, 3)
    const float* __restrict__ tau_arr,  // (K, N)
    const float* __restrict__ log_odds, // (K, N)
    const unsigned char* __restrict__ active, // (K, N)
    const float* __restrict__ R_all,    // (K, 9)
    const float* __restrict__ t_all,    // (K, 3)
    const float* __restrict__ c_obj,    // (K, 3)
    const float* __restrict__ gammas,   // (K,)
    const float* __restrict__ pts_c,    // (H, W, 3)
    const float* __restrict__ norm_c,   // (H, W, 3)
    const float* __restrict__ depth,    // (H, W)
    const unsigned char* __restrict__ good_n, // (H, W)
    const float* __restrict__ r_obj,    // (H, W, K)
    const float* __restrict__ r_occ,    // (H, W)
    const float* __restrict__ rgb_img,  // (H, W, 3) [0, 1] optional
    const float* __restrict__ surfel_rgb, // (K, N, 3) [0, 1] optional
    float* __restrict__ out_gH,         // (K, 28): g[0..5], H_ut[6..26], inliers[27]
    int K_obj, int N, int H, int W,
    float fx, float fy, float cx, float cy,
    const unsigned char* __restrict__ obs_mask, // (K, H, W) optional
    float eps_n, float sigma_coeff, float dist_gate, float w_photo, float min_robj
) {
    // One block (256 threads) per object m loops cleanly over N <= 4096 surfels with ZERO cross-block atomics!
    int m = blockIdx.x;
    if (m >= K_obj) return;
    int tid = threadIdx.x;

    const float* R = R_all + m * 9;
    const float* t = t_all + m * 3;
    float cx_o = c_obj[m * 3 + 0], cy_o = c_obj[m * 3 + 1], cz_o = c_obj[m * 3 + 2];
    float ccx = R[0] * cx_o + R[1] * cy_o + R[2] * cz_o + t[0];
    float ccy = R[3] * cx_o + R[4] * cy_o + R[5] * cz_o + t[1];
    float ccz = R[6] * cx_o + R[7] * cy_o + R[8] * cz_o + t[2];
    float gm = gammas[m];

    float loc_g[6] = {0, 0, 0, 0, 0, 0};
    float loc_H[21];
    for (int k = 0; k < 21; ++k) loc_H[k] = 0.0f;
    float loc_inl = 0.0f;

    if (gm >= 0.15f) {
        for (int i = tid; i < N; i += blockDim.x) {
            int kn = m * N + i;
            if (!active[kn]) continue;
            float mx = mu[kn * 3 + 0], my = mu[kn * 3 + 1], mz = mu[kn * 3 + 2];
            float qx = R[0] * mx + R[1] * my + R[2] * mz + t[0];
            float qy = R[3] * mx + R[4] * my + R[5] * mz + t[1];
            float qz = R[6] * mx + R[7] * my + R[8] * mz + t[2];
            if (qz < 0.08f) continue;

            float nox = n_obj[kn * 3 + 0], noy = n_obj[kn * 3 + 1], noz = n_obj[kn * 3 + 2];
            float ncx = R[0] * nox + R[1] * noy + R[2] * noz;
            float ncy = R[3] * nox + R[4] * noy + R[5] * noz;
            float ncz = R[6] * nox + R[7] * noy + R[8] * noz;
            float inv_qn = rsqrtf(qx * qx + qy * qy + qz * qz + 1e-10f);
            if ((ncx * qx + ncy * qy + ncz * qz) * inv_qn >= -0.15f) continue;

            int u = __float2int_rn(fx * qx / qz + cx);
            int v = __float2int_rn(fy * qy / qz + cy);
            if (u < 1 || u >= W - 1 || v < 1 || v >= H - 1) continue;
            int pix = v * W + u;
            if (!good_n[pix] || r_occ[pix] >= 0.35f) continue;
            if (obs_mask != nullptr && obs_mask[m * H * W + pix] == 0) continue;
            if (min_robj > 0.0f && r_obj[pix * K_obj + m] < min_robj) continue;

            // Block any pixel owned by another object (r_other >= 0.20)
            bool other_occ = false;
            for (int j = 0; j < K_obj; ++j) {
                if (j != m && r_obj[pix * K_obj + j] >= 0.20f) { other_occ = true; break; }
            }
            if (other_occ) continue;

            float zo = depth[pix];
            if (fabsf(qz - zo) >= dist_gate) continue;
            float n_ox = norm_c[pix * 3 + 0], n_oy = norm_c[pix * 3 + 1], n_oz = norm_c[pix * 3 + 2];
            float ndot = ncx * n_ox + ncy * n_oy + ncz * n_oz;
            if (ndot <= 0.35f) continue;

            // Rusinkiewicz O(theta^3) Symmetric Normal
            float sx = ncx + n_ox, sy = ncy + n_oy, sz = ncz + n_oz;
            float inv_sn = rsqrtf(sx * sx + sy * sy + sz * sz + 1e-10f);
            sx *= inv_sn; sy *= inv_sn; sz *= inv_sn;

            float yx = pts_c[pix * 3 + 0], yy = pts_c[pix * 3 + 1], yz = pts_c[pix * 3 + 2];
            float e = sx * (qx - yx) + sy * (qy - yy) + sz * (qz - yz);

            float dx_m = 0.5f * (qx + yx) - ccx;
            float dy_m = 0.5f * (qy + yy) - ccy;
            float dz_m = 0.5f * (qz + yz) - ccz;
            // J = [ mid_dq x n_sym | n_sym ]
            float J[6];
            J[0] = dy_m * sz - dz_m * sy;
            J[1] = dz_m * sx - dx_m * sz;
            J[2] = dx_m * sy - dy_m * sx;
            J[3] = sx; J[4] = sy; J[5] = sz;

            float sig_z = fminf(0.025f, fmaxf(0.0012f, sigma_coeff * zo * zo));
            float epi_v = 1.0f / fmaxf(1.0f, tau_arr[kn]);
            float sig2 = eps_n * eps_n + epi_v + sig_z * sig_z;
            float sig = sqrtf(sig2);
            float ae = fabsf(e);
            float w_hub = (ae > 3.0f * sig) ? (3.0f * sig / ae) : 1.0f;
            float beta = 1.0f / (1.0f + expf(-log_odds[kn]));
            float rk = fmaxf(0.12f, r_obj[pix * K_obj + m]);
            float w = (gm * beta * sqrtf(rk) * w_hub) / sig2;

            float we = w * e;
            for (int r = 0; r < 6; ++r) loc_g[r] += we * J[r];
            int p = 0;
            for (int r = 0; r < 6; ++r) {
                float wjr = w * J[r];
                for (int c = r; c < 6; ++c) loc_H[p++] += wjr * J[c];
            }
            loc_inl += 1.0f;

            // Optional Fused Sparse RGB Photometric Alignment (locks cylinder spin & planar texture at 0 extra kernel cost!)
            if (w_photo > 0.0f && rgb_img != nullptr && surfel_rgb != nullptr) {
                float uf = fx * qx / qz + cx;
                float vf = fy * qy / qz + cy;
                int u0 = (int)floorf(uf);
                int v0 = (int)floorf(vf);
                if (u0 >= 3 && u0 < W - 4 && v0 >= 3 && v0 < H - 4) {
                    // Reject silhouette/occlusion borders (depth jump across +/-2 px)
                    float zL = depth[v * W + (u - 2)], zR = depth[v * W + (u + 2)];
                    float zU = depth[(v - 2) * W + u], zD = depth[(v + 2) * W + u];
                    if (fabsf(zL - zo) < 0.02f && fabsf(zR - zo) < 0.02f && fabsf(zU - zo) < 0.02f && fabsf(zD - zo) < 0.02f) {
                        float fu = uf - (float)u0;
                        float fv = vf - (float)v0;
                        float inv_qz = 1.0f / qz;
                        float inv_qz2 = inv_qz * inv_qz;
                        float dqx = qx - ccx, dqy = qy - ccy, dqz = qz - ccz;
                        // Smooth 2px central gradient gives 4px capture basin; properly scaled to fill geometric nullspace!
                        float base_wc = w_photo * beta * sqrtf(rk) * 40.0f;
                        for (int ch = 0; ch < 3; ++ch) {
                            float c00 = rgb_img[(v0 * W + u0) * 3 + ch];
                            float c10 = rgb_img[(v0 * W + u0 + 1) * 3 + ch];
                            float c01 = rgb_img[((v0 + 1) * W + u0) * 3 + ch];
                            float c11 = rgb_img[((v0 + 1) * W + u0 + 1) * 3 + ch];
                            float I_val = (1.0f - fv) * ((1.0f - fu) * c00 + fu * c10) + fv * ((1.0f - fu) * c01 + fu * c11);
                            float gu = 0.25f * (rgb_img[(v * W + u + 2) * 3 + ch] - rgb_img[(v * W + u - 2) * 3 + ch]);
                            float gv = 0.25f * (rgb_img[((v + 2) * W + u) * 3 + ch] - rgb_img[((v - 2) * W + u) * 3 + ch]);
                            float g2 = gu * gu + gv * gv;
                            if (g2 < 2e-4f || g2 > 0.09f) continue;
                            float ec = I_val - surfel_rgb[kn * 3 + ch];
                            float aec = fabsf(ec);
                            float wh = (aec > 0.15f) ? (0.15f / aec) : 1.0f;
                            float wc = base_wc * wh;
                        float pcx = gu * fx * inv_qz;
                        float pcy = gv * fy * inv_qz;
                        float pcz = -(gu * fx * qx + gv * fy * qy) * inv_qz2;
                        float Jc[6];
                        Jc[0] = dqy * pcz - dqz * pcy;
                        Jc[1] = dqz * pcx - dqx * pcz;
                        Jc[2] = dqx * pcy - dqy * pcx;
                        Jc[3] = pcx; Jc[4] = pcy; Jc[5] = pcz;
                        float wce = wc * ec;
                        for (int r = 0; r < 6; ++r) loc_g[r] += wce * Jc[r];
                        int pp = 0;
                        for (int r = 0; r < 6; ++r) {
                            float wjr = wc * Jc[r];
                            for (int c = r; c < 6; ++c) loc_H[pp++] += wjr * Jc[c];
                        }
                        }
                    }
                }
            }
        }
    }

    // Shared-memory reduction across 256 threads -> thread 0 writes 28 floats directly (zero global atomics!)
    __shared__ float smem[28 * 8];  // 8 warps x 28 floats
    int lane = tid & 31;
    int warp = tid >> 5;
    auto warp_sum = [](float v) -> float {
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        return v;
    };
    for (int r = 0; r < 6; ++r) {
        float s = warp_sum(loc_g[r]);
        if (lane == 0) smem[warp * 28 + r] = s;
    }
    for (int k = 0; k < 21; ++k) {
        float s = warp_sum(loc_H[k]);
        if (lane == 0) smem[warp * 28 + 6 + k] = s;
    }
    float si = warp_sum(loc_inl);
    if (lane == 0) smem[warp * 28 + 27] = si;
    __syncthreads();

    if (tid < 28) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w * 28 + tid];
        out_gH[m * 28 + tid] = tot;
    }
}

// =========================================================================
// Kernel 5: Single-Warp In-Kernel 6x6 Cholesky LM + Object-Centric se(3) Exp
//           (Updates R_all, t_all IN-PLACE with ZERO CPU-GPU sync!)
// =========================================================================
__global__ void fused_se3_cholesky_step_kernel(
    const float* __restrict__ in_gH,    // (K, 28)
    const float* __restrict__ c_obj,    // (K, 3)
    float* __restrict__ R_all,          // (K, 9) in-place updated!
    float* __restrict__ t_all,          // (K, 3) in-place updated!
    int K_obj, float lam_lm
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= K_obj) return;
    const float* gH = in_gH + m * 28;
    if (gH[27] < 10.0f) return;

    double g[6];
    double A[6][6];
    for (int i = 0; i < 6; ++i) g[i] = (double)gH[i];
    int p = 6;
    for (int i = 0; i < 6; ++i) {
        for (int j = i; j < 6; ++j) {
            double v = (double)gH[p++];
            A[i][j] = v;
            A[j][i] = v;
        }
    }
    for (int i = 0; i < 6; ++i) {
        double d = (A[i][i] > 1.0) ? A[i][i] : 1.0;
        A[i][i] += (double)lam_lm * d + 1e-3;
    }

    // In-place 6x6 Cholesky L L^T = A
    double L[6][6] = {0};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-12) return;
                L[i][j] = sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[6], dx[6];
    for (int i = 0; i < 6; ++i) {
        double s = -g[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < 6; ++k) s -= L[k][i] * dx[k];
        dx[i] = s / L[i][i];
    }

    // Clamp trust region (max 0.30 rad, 0.035 m)
    float wx = (float)dx[0], wy = (float)dx[1], wz = (float)dx[2];
    float vx = (float)dx[3], vy = (float)dx[4], vz = (float)dx[5];
    float wn = sqrtf(wx * wx + wy * wy + wz * wz);
    if (wn > 0.30f) { float s = 0.30f / wn; wx *= s; wy *= s; wz *= s; wn = 0.30f; }
    float vn = sqrtf(vx * vx + vy * vy + vz * vz);
    if (vn > 0.035f) { float s = 0.035f / vn; vx *= s; vy *= s; vz *= s; }

    // Rodrigues dR = exp([w]_x)
    float th2 = wn * wn;
    float A_r = (wn < 1e-4f) ? (1.0f - th2 / 6.0f) : (sinf(wn) / wn);
    float B_r = (wn < 1e-4f) ? (0.5f - th2 / 24.0f) : ((1.0f - cosf(wn)) / th2);
    float dR[9];
    dR[0] = 1.0f - B_r * (wy * wy + wz * wz); dR[1] = -A_r * wz + B_r * wx * wy;      dR[2] =  A_r * wy + B_r * wx * wz;
    dR[3] =  A_r * wz + B_r * wx * wy;        dR[4] = 1.0f - B_r * (wx * wx + wz * wz); dR[5] = -A_r * wx + B_r * wy * wz;
    dR[6] = -A_r * wy + B_r * wx * wz;        dR[7] =  A_r * wx + B_r * wy * wz;      dR[8] = 1.0f - B_r * (wx * wx + wy * wy);

    float* R = R_all + m * 9;
    float* t = t_all + m * 3;
    float cx_o = c_obj[m * 3 + 0], cy_o = c_obj[m * 3 + 1], cz_o = c_obj[m * 3 + 2];
    float ccx = R[0] * cx_o + R[1] * cy_o + R[2] * cz_o + t[0];
    float ccy = R[3] * cx_o + R[4] * cy_o + R[5] * cz_o + t[1];
    float ccz = R[6] * cx_o + R[7] * cy_o + R[8] * cz_o + t[2];

    float Rn[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Rn[r * 3 + c] = dR[r * 3 + 0] * R[0 + c] + dR[r * 3 + 1] * R[3 + c] + dR[r * 3 + 2] * R[6 + c];
        }
    }
    float dtx = t[0] - ccx, dty = t[1] - ccy, dtz = t[2] - ccz;
    t[0] = dR[0] * dtx + dR[1] * dty + dR[2] * dtz + ccx + vx;
    t[1] = dR[3] * dtx + dR[4] * dty + dR[5] * dtz + ccy + vy;
    t[2] = dR[6] * dtx + dR[7] * dty + dR[8] * dtz + ccz + vz;
    for (int k = 0; k < 9; ++k) R[k] = Rn[k];
}


// =========================================================================
// Kernel 6: Fused Surfel Lifecycle (Normal-Only Kalman Hit Fusion +
//           Depth-Scaled Edge-Safe Carving + Per-Object Buried-Ghost Decay)
// =========================================================================
__global__ void fused_lifecycle_hit_carve_kernel(
    float* __restrict__ mu,             // (K, N, 3) in-place
    float* __restrict__ n_obj,          // (K, N, 3) in-place
    float* __restrict__ tau_arr,        // (K, N) in-place
    float* __restrict__ log_odds,       // (K, N) in-place
    unsigned char* __restrict__ active, // (K, N) in-place
    unsigned char* __restrict__ is_prior, // (K, N) in-place
    int* __restrict__ ghost_strikes,    // (K, N) in-place
    const float* __restrict__ R_all,    // (K, 9)
    const float* __restrict__ t_all,    // (K, 3)
    const float* __restrict__ gammas,   // (K,)
    const float* __restrict__ pts_c,    // (H, W, 3)
    const float* __restrict__ norm_c,   // (H, W, 3)
    const float* __restrict__ depth,    // (H, W)
    const unsigned char* __restrict__ good_n, // (H, W)
    const float* __restrict__ r_obj,    // (H, W, K)
    const float* __restrict__ r_occ,    // (H, W)
    const float* __restrict__ alpha,    // (H, W, K)
    const float* __restrict__ rgb_img,  // (H, W, 3) optional
    float* __restrict__ surfel_rgb,     // (K, N, 3) optional
    int* __restrict__ free_slots,       // (K, N) compacted inactive slot indices for Kernel 7!
    int* __restrict__ free_count,       // (K,)
    int K_obj, int N, int H, int W,
    float fx, float fy, float cx, float cy, float sigma_coeff
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= K_obj || i >= N) return;
    int kn = m * N + i;

    if (!active[kn]) {
        int slot = atomicAdd(&free_count[m], 1);
        if (slot < N) free_slots[m * N + slot] = i;
        return;
    }

    const float* R = R_all + m * 9;
    const float* t = t_all + m * 3;
    float mx = mu[kn * 3 + 0], my = mu[kn * 3 + 1], mz = mu[kn * 3 + 2];
    float qx = R[0] * mx + R[1] * my + R[2] * mz + t[0];
    float qy = R[3] * mx + R[4] * my + R[5] * mz + t[1];
    float qz = R[6] * mx + R[7] * my + R[8] * mz + t[2];
    if (qz < 0.08f) return;

    int u = __float2int_rn(fx * qx / qz + cx);
    int v = __float2int_rn(fy * qy / qz + cy);
    if (u < 1 || u >= W - 1 || v < 1 || v >= H - 1) return;
    int pix = v * W + u;
    if (!good_n[pix]) return;

    float nox = n_obj[kn * 3 + 0], noy = n_obj[kn * 3 + 1], noz = n_obj[kn * 3 + 2];
    float ncx = R[0] * nox + R[1] * noy + R[2] * noz;
    float ncy = R[3] * nox + R[4] * noy + R[5] * noz;
    float ncz = R[6] * nox + R[7] * noy + R[8] * noz;
    float inv_qn = rsqrtf(qx * qx + qy * qy + qz * qz + 1e-10f);
    bool front = ((ncx * qx + ncy * qy + ncz * qz) * inv_qn < -0.25f);
    if (!front) return;

    float zp = depth[pix];
    float ro = r_obj[pix * K_obj + m];
    float rocc = r_occ[pix];
    float ak = alpha[pix * K_obj + m];
    float np_x = norm_c[pix * 3 + 0], np_y = norm_c[pix * 3 + 1], np_z = norm_c[pix * 3 + 2];
    float ndot = ncx * np_x + ncy * np_y + ncz * np_z;

    float sig_z = fminf(0.03f, fmaxf(0.0015f, sigma_coeff * zp * zp));
    float tau_carve = fmaxf(0.012f, 3.0f * sig_z);

    // 1. Normal-Only Kalman Hit Fusion
    float yx = pts_c[pix * 3 + 0], yy = pts_c[pix * 3 + 1], yz = pts_c[pix * 3 + 2];
    float signed_d = (yx - qx) * ncx + (yy - qy) * ncy + (yz - qz) * ncz;
    if (ro > 0.60f && rocc < 0.15f && ndot > 0.45f && fabsf(signed_d) < 2.0f * tau_carve) {
        float tau_old = tau_arr[kn];
        tau_old = tau_old / (1.0f + 1e-6f * tau_old);
        float tau_b = 1.0f / (sig_z * sig_z + 2e-6f);
        float K_gain = tau_b / (tau_old + tau_b);
        // Normal-only position update in canonical object frame (zero tangential sliding!)
        float step_n = K_gain * signed_d;
        mu[kn * 3 + 0] = mx + step_n * nox;
        mu[kn * 3 + 1] = my + step_n * noy;
        mu[kn * 3 + 2] = mz + step_n * noz;
        // Map observed normal into canonical frame via R^T and smooth
        float n_obs_ox = R[0] * np_x + R[3] * np_y + R[6] * np_z;
        float n_obs_oy = R[1] * np_x + R[4] * np_y + R[7] * np_z;
        float n_obs_oz = R[2] * np_x + R[5] * np_y + R[8] * np_z;
        float w_n = 0.25f * K_gain;
        float nnx = (1.0f - w_n) * nox + w_n * n_obs_ox;
        float nny = (1.0f - w_n) * noy + w_n * n_obs_oy;
        float nnz = (1.0f - w_n) * noz + w_n * n_obs_oz;
        float inv_nn = rsqrtf(nnx * nnx + nny * nny + nnz * nnz + 1e-10f);
        n_obj[kn * 3 + 0] = nnx * inv_nn;
        n_obj[kn * 3 + 1] = nny * inv_nn;
        n_obj[kn * 3 + 2] = nnz * inv_nn;
        if (rgb_img != nullptr && surfel_rgb != nullptr) {
            float w_c = 0.08f;
            surfel_rgb[kn * 3 + 0] = (1.0f - w_c) * surfel_rgb[kn * 3 + 0] + w_c * rgb_img[pix * 3 + 0];
            surfel_rgb[kn * 3 + 1] = (1.0f - w_c) * surfel_rgb[kn * 3 + 1] + w_c * rgb_img[pix * 3 + 1];
            surfel_rgb[kn * 3 + 2] = (1.0f - w_c) * surfel_rgb[kn * 3 + 2] + w_c * rgb_img[pix * 3 + 2];
        }
        tau_arr[kn] = fminf(tau_old + tau_b, 4.0e5f);
        log_odds[kn] = fminf(5.0f, log_odds[kn] + 0.6f);
        if (rgb_img != nullptr && surfel_rgb != nullptr) {
        surfel_rgb[kn * 3 + 0] = rgb_img[pix * 3 + 0];
        surfel_rgb[kn * 3 + 1] = rgb_img[pix * 3 + 1];
        surfel_rgb[kn * 3 + 2] = rgb_img[pix * 3 + 2];
    }
    is_prior[kn] = 0;
        ghost_strikes[kn] = 0;
        return;
    }

    // 2. Depth-Scaled Edge-Safe Free-Space Ray Carving
    if (gammas[m] > 0.5f && (ak <= 0.05f || ak >= 0.95f) && rocc < 0.10f && zp > qz + tau_carve) {
        float lo = log_odds[kn] - 1.2f;
        log_odds[kn] = lo;
        if (lo < -1.5f) {
            active[kn] = 0;
            int slot = atomicAdd(&free_count[m], 1);
            if (slot < N) free_slots[m * N + slot] = i;
        }
        return;
    }

    // 3. Per-Object Front-Facing Buried-Ghost Prior Decay
    if (is_prior[kn] && ro > 0.80f && ndot > 0.50f && qz > zp + tau_carve) {
        int gs = ghost_strikes[kn] + 1;
        ghost_strikes[kn] = gs;
        float lo = log_odds[kn] - 0.8f;
        log_odds[kn] = lo;
        if (gs >= 3 || lo < -1.5f) {
            active[kn] = 0;
            int slot = atomicAdd(&free_count[m], 1);
            if (slot < N) free_slots[m * N + slot] = i;
        }
    }
}

// =========================================================================
// Kernel 7: Fused O(1)-Tile Metric-Stride Surfel Birth on Newly Revealed Backsides
//           (Zero torch.cdist! Uses shared-memory 16x16 tile_lists directly!)
// =========================================================================
__global__ void fused_metric_birth_kernel(
    float* __restrict__ mu,             // (K, N, 3)
    float* __restrict__ n_obj,          // (K, N, 3)
    float* __restrict__ scale,          // (K, N, 2)
    float* __restrict__ area,           // (K, N)
    float* __restrict__ tau_arr,        // (K, N)
    float* __restrict__ log_odds,       // (K, N)
    unsigned char* __restrict__ active, // (K, N)
    unsigned char* __restrict__ is_prior, // (K, N)
    const float* __restrict__ R_all,    // (K, 9)
    const float* __restrict__ t_all,    // (K, 3)
    const float* __restrict__ s_metric, // (K,)
    const float* __restrict__ gammas,   // (K,)
    const float* __restrict__ pts_c,    // (H, W, 3)
    const float* __restrict__ norm_c,   // (H, W, 3)
    const float* __restrict__ depth,    // (H, W)
    const unsigned char* __restrict__ good_n, // (H, W)
    const float* __restrict__ r_obj,    // (H, W, K)
    const float* __restrict__ r_occ,    // (H, W)
    const float* __restrict__ alpha,    // (H, W, K)
    const int* __restrict__ tile_counts,// (K, nTiles)
    const int* __restrict__ tile_lists, // (K, nTiles, 128)
    const int* __restrict__ free_slots, // (K, N)
    const int* __restrict__ free_count, // (K,)
    int* __restrict__ birth_cursor,     // (K,) atomic spawn counter (capped at max_new!)
    const float* __restrict__ rgb_img,  // (H, W, 3) optional
    float* __restrict__ surfel_rgb,     // (K, N, 3) optional
    const float* __restrict__ max_rad2, // (K,) optional canonical bounding radius^2
    const unsigned char* __restrict__ obs_mask, // (K, H, W) optional hand-safe mask
    int K_obj, int N, int H, int W, int tiles_x, int tiles_y,
    int stride_px, int max_new, float fx, float bg_z_approx
) {
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    int m = blockIdx.z;
    if (m >= K_obj || gammas[m] < 0.45f) return;
    int x = gx * stride_px + (stride_px >> 1);
    int y = gy * stride_px + (stride_px >> 1);
    if (x < 2 || x >= W - 2 || y < 2 || y >= H - 2) return;
    int pix = y * W + x;
    if (!good_n[pix] || r_occ[pix] >= 0.15f) return;

    float ak = alpha[pix * K_obj + m];
    if (ak >= 0.65f) return;
    if (obs_mask != nullptr && obs_mask[m * H * W + pix] == 0) return;
    float zp = depth[pix];
    float ro = r_obj[pix * K_obj + m];
    bool fg_depth = (zp > 0.08f && zp < bg_z_approx - 0.04f);
    if (!(ro > 0.30f || fg_depth || obs_mask != nullptr)) return;

    // Never spawn on another object!
    for (int j = 0; j < K_obj; ++j) {
        if (j != m && r_obj[pix * K_obj + j] > 0.25f) return;
    }

    // Transform candidate observed 3D point into canonical frame via R^T (y - t)
    const float* R = R_all + m * 9;
    const float* t = t_all + m * 3;
    float yx = pts_c[pix * 3 + 0], yy = pts_c[pix * 3 + 1], yz = pts_c[pix * 3 + 2];
    float dx = yx - t[0], dy = yy - t[1], dz = yz - t[2];
    float cmx = R[0] * dx + R[3] * dy + R[6] * dz;
    float cmy = R[1] * dx + R[4] * dy + R[7] * dz;
    float cmz = R[2] * dx + R[5] * dy + R[8] * dz;

    // O(1) Local 3x3 Tile-Neighborhood 3D Connectivity & Spacing Guard!
    int tx0 = max(0, (x / 16) - 1), tx1 = min(tiles_x - 1, (x / 16) + 1);
    int ty0 = max(0, (y / 16) - 1), ty1 = min(tiles_y - 1, (y / 16) + 1);
    int nTiles = tiles_x * tiles_y;
    float sm = s_metric[m];
    float min_d2 = 1e6f;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            int tid = ty * tiles_x + tx;
            int cnt = min(128, tile_counts[m * nTiles + tid]);
            for (int j = 0; j < cnt; ++j) {
                int sid = tile_lists[(m * nTiles + tid) * 128 + j];
                int skn = m * N + sid;
                float ex = cmx - mu[skn * 3 + 0];
                float ey = cmy - mu[skn * 3 + 1];
                float ez = cmz - mu[skn * 3 + 2];
                float d2 = ex * ex + ey * ey + ez * ez;
                if (d2 < min_d2) min_d2 = d2;
            }
        }
    }
    float lo2 = (0.72f * sm) * (0.72f * sm);
    float hi2 = (3.4f * sm) * (3.4f * sm);
    if (max_rad2 != nullptr && (cmx * cmx + cmy * cmy + cmz * cmz) > max_rad2[m]) return;
    if (min_d2 <= lo2 || min_d2 >= hi2) return;

    // Claim a free slot atomically (capped at max_new per frame and available free_count)
    int b_idx = atomicAdd(&birth_cursor[m], 1);
    if (b_idx >= max_new || b_idx >= free_count[m]) return;
    int slot = free_slots[m * N + b_idx];
    int kn = m * N + slot;

    float npx = norm_c[pix * 3 + 0], npy = norm_c[pix * 3 + 1], npz = norm_c[pix * 3 + 2];
    float nox = R[0] * npx + R[3] * npy + R[6] * npz;
    float noy = R[1] * npx + R[4] * npy + R[7] * npz;
    float noz = R[2] * npx + R[5] * npy + R[8] * npz;
    float inv_n = rsqrtf(nox * nox + noy * noy + noz * noz + 1e-10f);
    float inv_y = rsqrtf(yx * yx + yy * yy + yz * yz + 1e-10f);
    float cos_f = fmaxf(0.28f, fabsf((npx * yx + npy * yy + npz * yz) * inv_y));
    float eff_s = (float)stride_px * zp / fx;
    float eff_area = (eff_s * eff_s) / cos_f;
    float eff_rad = fminf(1.15f * sm, 0.65f * eff_s);

    mu[kn * 3 + 0] = cmx; mu[kn * 3 + 1] = cmy; mu[kn * 3 + 2] = cmz;
    n_obj[kn * 3 + 0] = nox * inv_n; n_obj[kn * 3 + 1] = noy * inv_n; n_obj[kn * 3 + 2] = noz * inv_n;
    scale[kn * 2 + 0] = eff_rad; scale[kn * 2 + 1] = eff_rad;
    area[kn] = eff_area;
    tau_arr[kn] = 1.0f / (0.0025f * 0.0025f);
    log_odds[kn] = 1.2f;
    is_prior[kn] = 0;
    active[kn] = 1;
}

} // extern "C"
"""


def _check_drv(res):
    err = res[0] if isinstance(res, tuple) else res
    if err != cu_drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA Driver error: {err}")
    return res[1:] if isinstance(res, tuple) and len(res) > 2 else (res[1] if isinstance(res, tuple) and len(res) == 2 else None)


def _check_nvrtc(res):
    err = res[0] if isinstance(res, tuple) else res
    if err != cu_nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"NVRTC error: {err}")
    return res[1:] if isinstance(res, tuple) and len(res) > 2 else (res[1] if isinstance(res, tuple) and len(res) == 2 else None)


class FusedBayesSurfelCUDA:
    """NVRTC-compiled Blackwell CUDA C++ engine for BayesSurfel-6D v2 (CUDA-Graph safe!)."""

    def __init__(self) -> None:
        # Ensure PyTorch CUDA context is initialized first
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"--gpu-architecture=compute_{major}{minor}"

        prog = _check_nvrtc(cu_nvrtc.nvrtcCreateProgram(CUDA_SRC.encode("utf-8"), b"bayessurfel.cu", 0, [], []))
        opts = [arch.encode("utf-8"), b"--use_fast_math", b"-std=c++17"]
        err_c = cu_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
        if err_c != cu_nvrtc.nvrtcResult.NVRTC_SUCCESS:
            log_sz = _check_nvrtc(cu_nvrtc.nvrtcGetProgramLogSize(prog))
            log_buf = b" " * log_sz
            cu_nvrtc.nvrtcGetProgramLog(prog, log_buf)
            raise RuntimeError(f"NVRTC compile failed ({arch}):\n{log_buf.decode('utf-8', errors='ignore')}")

        ptx_sz = _check_nvrtc(cu_nvrtc.nvrtcGetPTXSize(prog))
        ptx = b" " * ptx_sz
        _check_nvrtc(cu_nvrtc.nvrtcGetPTX(prog, ptx))
        cu_nvrtc.nvrtcDestroyProgram(prog)

        self.module = _check_drv(cu_drv.cuModuleLoadData(ptx))
        self.k_prep = _check_drv(cu_drv.cuModuleGetFunction(self.module, b"fused_prep_rgbd_kernel"))
        self.k_proj = _check_drv(cu_drv.cuModuleGetFunction(self.module, b"project_and_bin_surfels_kernel"))
        self.k_estep = _check_drv(cu_drv.cuModuleGetFunction(self.module, b"fused_tile_estep_kernel"))
        self.k_mstep = _check_drv(cu_drv.cuModuleGetFunction(self.module, b"fused_surfel_mstep_kernel"))
        self.k_solve = _check_drv(cu_drv.cuModuleGetFunction(self.module, b"fused_se3_cholesky_step_kernel"))
        self.k_life = _check_drv(cu_drv.cuModuleGetFunction(self.module, b"fused_lifecycle_hit_carve_kernel"))
        self.k_birth = _check_drv(cu_drv.cuModuleGetFunction(self.module, b"fused_metric_birth_kernel"))

    @staticmethod
    def _launch(fn, grid, block, args, stream_ptr: int):
        # Pack ctypes argument pointers
        c_args = []
        for a in args:
            if a is None:
                c_args.append(ctypes.c_uint64(0))
            elif isinstance(a, torch.Tensor):
                c_args.append(ctypes.c_uint64(a.data_ptr()))
            elif isinstance(a, int):
                c_args.append(ctypes.c_int(a))
            elif isinstance(a, float):
                c_args.append(ctypes.c_float(a))
            else:
                raise TypeError(f"Unsupported arg type: {type(a)}")
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(x) for x in c_args])
        err = cu_drv.cuLaunchKernel(
            fn,
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            0, stream_ptr, ptrs, 0,
        )[0]
        if err != cu_drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernel failed: {err}")

    def run_fused_frame(
        self,
        # Static pre-allocated tensors (CUDA-Graph safe!)
        rgb: torch.Tensor,
        depth: torch.Tensor,
        mu: torch.Tensor,
        n_obj: torch.Tensor,
        scale: torch.Tensor,
        area: torch.Tensor,
        tau_arr: torch.Tensor,
        log_odds: torch.Tensor,
        active: torch.Tensor,
        R_all: torch.Tensor,
        t_all: torch.Tensor,
        c_obj: torch.Tensor,
        gammas: torch.Tensor,
        hist_obj: torch.Tensor,
        bg_hist: torch.Tensor,
        bg_z_med: torch.Tensor,
        bg_z_std: torch.Tensor,
        # Workspace buffers
        bufs: dict[str, torch.Tensor],
        K_params: tuple[float, float, float, float],
        n_iters: int = 8,
        surfel_rgb: torch.Tensor | None = None,
        w_photo: float = 0.0,
        obs_mask: torch.Tensor | None = None,
        min_robj: float = 0.0,
    ) -> None:
        """Execute ONE complete frame (Fused Prep + 2x Tile E-Step + 8x Surfel M-Step + 8x In-Kernel Cholesky SE(3) Exp)
        with ZERO host-device synchronizations — 100% capturable inside torch.cuda.CUDAGraph()!"""
        stream = torch.cuda.current_stream().cuda_stream
        K_obj, N, _ = mu.shape
        H, W, _ = rgb.shape
        tiles_x = (W + 15) // 16
        tiles_y = (H + 15) // 16
        fx, fy, cx, cy = K_params

        # 1. Fused RGB->Lab + 3x3 edge-preserving depth + normals + edges
        self._launch(
            self.k_prep,
            (tiles_x, tiles_y, 1), (16, 16, 1),
            [rgb, depth, bufs["lab"], bufs["pts"], bufs["norm"], bufs["good_n"], H, W, fx, fy, cx, cy, 0.015],
            stream,
        )

        # 2. Iterative Dual-Domain Layered-EM (E-step at it=0 and it=4; M-step + Cholesky every iter!)
        for it in range(n_iters):
            if it == 0 or it == 4:
                bufs["tile_counts"].zero_()
                self._launch(
                    self.k_proj,
                    ((N + 255) // 256, K_obj, 1), (256, 1, 1),
                    [mu, n_obj, scale, area, log_odds, active, R_all, t_all,
                     bufs["proj_buf"], bufs["tile_counts"], bufs["tile_lists"],
                     K_obj, N, H, W, tiles_x, tiles_y, fx, fy, cx, cy, 0.0012, 0.25],
                    stream,
                )
                self._launch(
                    self.k_estep,
                    (tiles_x, tiles_y, 1), (16, 16, 1),
                    [bufs["lab"], depth, bufs["proj_buf"], hist_obj, bg_hist, bg_z_med, bg_z_std, gammas,
                     bufs["tile_counts"], bufs["tile_lists"],
                     bufs["r_obj"], bufs["r_occ"], bufs["alpha"],
                     K_obj, N, H, W, tiles_x, tiles_y, 0.10],
                    stream,
                )

            dist_gate = 0.040 if it < 3 else 0.026
            self._launch(
                self.k_mstep,
                (K_obj, 1, 1), (256, 1, 1),
                [mu, n_obj, tau_arr, log_odds, active, R_all, t_all, c_obj, gammas,
                 bufs["pts"], bufs["norm"], depth, bufs["good_n"], bufs["r_obj"], bufs["r_occ"],
                 rgb, surfel_rgb,
                 bufs["gH"], K_obj, N, H, W, fx, fy, cx, cy, obs_mask, 0.0012, 0.005, dist_gate, float(w_photo), float(min_robj)],
                stream,
            )
            self._launch(
                self.k_solve,
                (1, 1, 1), (32, 1, 1),
                [bufs["gH"], c_obj, R_all, t_all, K_obj, 0.01],
                stream,
            )


    def run_fused_lifecycle(
        self,
        depth: torch.Tensor,
        mu: torch.Tensor,
        n_obj: torch.Tensor,
        scale: torch.Tensor,
        area: torch.Tensor,
        tau_arr: torch.Tensor,
        log_odds: torch.Tensor,
        active: torch.Tensor,
        is_prior: torch.Tensor,
        ghost_strikes: torch.Tensor,
        R_all: torch.Tensor,
        t_all: torch.Tensor,
        s_metric: torch.Tensor,
        gammas: torch.Tensor,
        bufs: dict[str, torch.Tensor],
        K_params: tuple[float, float, float, float],
        stride_px: int = 3,
        max_new: int = 96,
        bg_z_approx: float = 0.78,
        rgb: torch.Tensor | None = None,
        surfel_rgb: torch.Tensor | None = None,
        max_rad2: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
    ) -> None:
        """Execute full online surfel lifecycle (Kalman hit fusion + carving + ghost decay + O(1) tile birth)
        100% on GPU with ZERO host sync — fully capturable inside torch.cuda.CUDAGraph()!"""
        stream = torch.cuda.current_stream().cuda_stream
        K_obj, N, _ = mu.shape
        H, W = depth.shape
        tiles_x = (W + 15) // 16
        tiles_y = (H + 15) // 16
        fx, fy, cx, cy = K_params

        bufs["free_count"].zero_()
        bufs["birth_cursor"].zero_()
        # Refresh projection/tile lists at converged pose for O(1) birth neighborhood check
        bufs["tile_counts"].zero_()
        self._launch(
            self.k_proj,
            ((N + 255) // 256, K_obj, 1), (256, 1, 1),
            [mu, n_obj, scale, area, log_odds, active, R_all, t_all,
             bufs["proj_buf"], bufs["tile_counts"], bufs["tile_lists"],
             K_obj, N, H, W, tiles_x, tiles_y, fx, fy, cx, cy, 0.0012, 0.25],
            stream,
        )
        self._launch(
            self.k_life,
            ((N + 255) // 256, K_obj, 1), (256, 1, 1),
            [mu, n_obj, tau_arr, log_odds, active, is_prior, ghost_strikes,
             R_all, t_all, gammas, bufs["pts"], bufs["norm"], depth, bufs["good_n"],
             bufs["r_obj"], bufs["r_occ"], bufs["alpha"],
             rgb, surfel_rgb,
             bufs["free_slots"], bufs["free_count"],
             K_obj, N, H, W, fx, fy, cx, cy, 0.005],
            stream,
        )
        gx = (W + stride_px - 1) // stride_px
        gy = (H + stride_px - 1) // stride_px
        self._launch(
            self.k_birth,
            ((gx + 15) // 16, (gy + 15) // 16, K_obj), (16, 16, 1),
            [mu, n_obj, scale, area, tau_arr, log_odds, active, is_prior,
             R_all, t_all, s_metric, gammas, bufs["pts"], bufs["norm"], depth, bufs["good_n"],
             bufs["r_obj"], bufs["r_occ"], bufs["alpha"],
             bufs["tile_counts"], bufs["tile_lists"],
             bufs["free_slots"], bufs["free_count"], bufs["birth_cursor"],
             rgb, surfel_rgb, max_rad2, obs_mask,
             K_obj, N, H, W, tiles_x, tiles_y, stride_px, max_new, fx, bg_z_approx],
            stream,
        )

    @staticmethod
    def alloc_workspace(K_obj: int, N: int, H: int, W: int, device: str = "cuda") -> dict[str, torch.Tensor]:
        tiles_x = (W + 15) // 16
        tiles_y = (H + 15) // 16
        nTiles = tiles_x * tiles_y
        return {
            "lab": torch.empty((H, W, 3), device=device, dtype=torch.float32),
            "pts": torch.empty((H, W, 3), device=device, dtype=torch.float32),
            "norm": torch.empty((H, W, 3), device=device, dtype=torch.float32),
            "good_n": torch.empty((H, W), device=device, dtype=torch.uint8),
            "proj_buf": torch.empty((K_obj, N, 8), device=device, dtype=torch.float32),
            "tile_counts": torch.empty((K_obj, nTiles), device=device, dtype=torch.int32),
            "tile_lists": torch.empty((K_obj, nTiles, MAX_TILE_SURFELS), device=device, dtype=torch.int32),
            "r_obj": torch.empty((H, W, K_obj), device=device, dtype=torch.float32),
            "r_occ": torch.empty((H, W), device=device, dtype=torch.float32),
            "alpha": torch.empty((H, W, K_obj), device=device, dtype=torch.float32),
            "gH": torch.empty((K_obj, 28), device=device, dtype=torch.float32),
            "free_slots": torch.empty((K_obj, N), device=device, dtype=torch.int32),
            "free_count": torch.empty((K_obj,), device=device, dtype=torch.int32),
            "birth_cursor": torch.empty((K_obj,), device=device, dtype=torch.int32),
        }
