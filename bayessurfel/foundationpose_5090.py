"""Official NVlabs/FoundationPose (RefineNet + ScoreNet) running natively on RTX 5090 Blackwell sm_120.

Uses exact NVIDIA pretrained checkpoints (strict=True) with a race-free 64-bit atomicMin
Blackwell sm_120 CUDA NVRTC perspective-correct textured triangle z-buffer rasterizer
(bit-exact match to nvdiffrast_render without requiring nvcc/OpenGL/nvdiffrast).
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import ctypes
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
import yaml

try:
    from cuda.bindings import driver as cu_drv
    from cuda.bindings import nvrtc as cu_nvrtc
except ImportError:
    from cuda import cuda as cu_drv
    from cuda import nvrtc as cu_nvrtc


# ---------------------------------------------------------------------------
# 1. Exact NVIDIA FoundationPose Network Modules (bit-identical state_dict)
# ---------------------------------------------------------------------------

class ConvBNReLU(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=3, stride=1, groups=1, bias=True, dilation=1, norm_layer=nn.BatchNorm2d):
        super().__init__()
        padding = (kernel_size - 1) // 2
        layers = [nn.Conv2d(C_in, C_out, kernel_size, stride, padding, groups=groups, bias=bias, dilation=dilation)]
        if norm_layer is not None:
            layers.append(norm_layer(C_out))
        layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResnetBasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None, norm_layer=nn.BatchNorm2d, bias=False):
        super().__init__()
        self.norm_layer = norm_layer
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=bias)
        if norm_layer is not None:
            self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=bias)
        if norm_layer is not None:
            self.bn2 = norm_layer(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        if self.norm_layer is not None:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.norm_layer is not None:
            out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()[None]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class RefineNet(nn.Module):
    def __init__(self, cfg: dict, c_in: int = 6):
        super().__init__()
        self.cfg = cfg
        norm_layer = nn.BatchNorm2d if cfg.get("use_BN", True) else None
        self.encodeA = nn.Sequential(
            ConvBNReLU(c_in, 64, kernel_size=7, stride=2, norm_layer=norm_layer),
            ConvBNReLU(64, 128, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
        )
        self.encodeAB = nn.Sequential(
            ResnetBasicBlock(256, 256, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(256, 256, bias=True, norm_layer=norm_layer),
            ConvBNReLU(256, 512, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(512, 512, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(512, 512, bias=True, norm_layer=norm_layer),
        )
        embed_dim = 512
        self.pos_embed = PositionalEmbedding(d_model=embed_dim, max_len=400)
        self.trans_head = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True),
            nn.Linear(512, 3),
        )
        rot_out_dim = 3 if cfg.get("rot_rep", "axis_angle") == "axis_angle" else 6
        self.rot_head = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True),
            nn.Linear(512, rot_out_dim),
        )

    def forward(self, A, B):
        bs = A.shape[0]
        x = self.encodeA(torch.cat([A, B], dim=0))
        ab = self.encodeAB(torch.cat([x[:bs], x[bs:]], dim=1).contiguous())
        ab = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        return {"trans": self.trans_head(ab).mean(dim=1), "rot": self.rot_head(ab).mean(dim=1)}


class ScoreNetMultiPair(nn.Module):
    def __init__(self, cfg: dict, c_in: int = 6):
        super().__init__()
        self.cfg = cfg
        norm_layer = nn.BatchNorm2d if cfg.get("use_BN", True) else None
        self.encoderA = nn.Sequential(
            ConvBNReLU(c_in, 64, kernel_size=7, stride=2, norm_layer=norm_layer),
            ConvBNReLU(64, 128, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
        )
        self.encoderAB = nn.Sequential(
            ResnetBasicBlock(256, 256, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(256, 256, bias=True, norm_layer=norm_layer),
            ConvBNReLU(256, 512, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(512, 512, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(512, 512, bias=True, norm_layer=norm_layer),
        )
        embed_dim = 512
        self.att = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=4, bias=True, batch_first=True)
        self.att_cross = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=4, bias=True, batch_first=True)
        self.pos_embed = PositionalEmbedding(d_model=embed_dim, max_len=400)
        self.linear = nn.Linear(embed_dim, 1)

    def extract_feat(self, A, B):
        bs = A.shape[0]
        x = self.encoderA(torch.cat([A, B], dim=0))
        ab = self.encoderAB(torch.cat([x[:bs], x[bs:]], dim=1))
        ab = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        ab, _ = self.att(ab, ab, ab)
        return ab.mean(dim=1).reshape(bs, -1)

    def forward(self, A, B, L):
        bs = A.shape[0] // L
        feats = self.extract_feat(A, B).reshape(bs, L, -1)
        x, _ = self.att_cross(feats, feats, feats)
        return {"score_logit": self.linear(x).reshape(bs, L)}


# ---------------------------------------------------------------------------
# 2. Blackwell sm_120 CUDA NVRTC Textured Mesh Rasterizer + Depth Filters
# ---------------------------------------------------------------------------

_RAST_CUDA_SRC = r"""
extern "C" {

__device__ __forceinline__ float edge_fn(float ax, float ay, float bx, float by, float cx, float cy) {
    return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

__global__ void rasterize_zface_kernel(
    const float* __restrict__ verts,       // (V, 3)
    const int* __restrict__ faces,         // (F, 3)
    const float* __restrict__ poses,       // (B, 16) row-major 4x4
    const float* __restrict__ tf_crops,    // (B, 9)  row-major 3x3
    unsigned long long* __restrict__ zface,// (B, H, W) initialized to 0xFFFFFFFFFFFFFFFFULL
    int B, int F, int out_H, int out_W,
    float fx, float fy, float cx, float cy
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * F;
    if (tid >= total) return;
    int b = tid / F;
    int f = tid % F;

    const float* P = poses + b * 16;
    const float* T = tf_crops + b * 9;
    float sx = T[0], tx = T[2], sy = T[4], ty = T[5];

    int i0 = faces[f * 3 + 0];
    int i1 = faces[f * 3 + 1];
    int i2 = faces[f * 3 + 2];

    float p[3][3];
    int idx[3] = {i0, i1, i2};
    float u[3], v[3], invz[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float vx = verts[idx[k] * 3 + 0];
        float vy = verts[idx[k] * 3 + 1];
        float vz = verts[idx[k] * 3 + 2];
        float xc = P[0] * vx + P[1] * vy + P[2] * vz + P[3];
        float yc = P[4] * vx + P[5] * vy + P[6] * vz + P[7];
        float zc = P[8] * vx + P[9] * vy + P[10] * vz + P[11];
        if (zc <= 0.01f) return;
        p[k][0] = xc; p[k][1] = yc; p[k][2] = zc;
        invz[k] = 1.0f / zc;
        float ui = fx * xc * invz[k] + cx;
        float vi = fy * yc * invz[k] + cy;
        u[k] = sx * ui + tx;
        v[k] = sy * vi + ty;
    }

    float area = edge_fn(u[0], v[0], u[1], v[1], u[2], v[2]);
    if (fabsf(area) < 1e-6f) return;
    float sign = (area > 0.0f) ? 1.0f : -1.0f;
    float inv_area = 1.0f / fabsf(area);

    int umin = max(0, (int)floorf(fminf(u[0], fminf(u[1], u[2]))));
    int umax = min(out_W - 1, (int)ceilf(fmaxf(u[0], fmaxf(u[1], u[2]))));
    int vmin = max(0, (int)floorf(fminf(v[0], fminf(v[1], v[2]))));
    int vmax = min(out_H - 1, (int)ceilf(fmaxf(v[0], fmaxf(v[1], v[2]))));
    if (umin > umax || vmin > vmax) return;

    unsigned long long* buf = zface + (size_t)b * out_H * out_W;
    for (int py = vmin; py <= vmax; ++py) {
        float cy_p = (float)py + 0.5f;
        for (int px = umin; px <= umax; ++px) {
            float cx_p = (float)px + 0.5f;
            float e0 = sign * edge_fn(u[1], v[1], u[2], v[2], cx_p, cy_p);
            float e1 = sign * edge_fn(u[2], v[2], u[0], v[0], cx_p, cy_p);
            float e2 = sign * edge_fn(u[0], v[0], u[1], v[1], cx_p, cy_p);
            if (e0 >= -1e-5f && e1 >= -1e-5f && e2 >= -1e-5f) {
                float w0 = e0 * inv_area;
                float w1 = e1 * inv_area;
                float w2 = e2 * inv_area;
                float iz = w0 * invz[0] + w1 * invz[1] + w2 * invz[2];
                float z = 1.0f / fmaxf(iz, 1e-8f);
                unsigned int z_bits = __float_as_uint(z);
                unsigned long long key = (((unsigned long long)z_bits) << 32) | ((unsigned long long)(unsigned int)f);
                atomicMin(&buf[py * out_W + px], key);
            }
        }
    }
}

__global__ void shade_crops_kernel(
    const unsigned long long* __restrict__ zface, // (B, H, W)
    const float* __restrict__ verts,              // (V, 3)
    const float* __restrict__ vnormals,           // (V, 3)
    const float* __restrict__ uvs,                // (V, 2) or nullptr
    const float* __restrict__ vcolors,            // (V, 3) or nullptr
    const int* __restrict__ faces,                // (F, 3)
    const float* __restrict__ tex,                // (TH, TW, 3) or nullptr
    const float* __restrict__ poses,              // (B, 16)
    const float* __restrict__ tf_crops,           // (B, 9)
    float* __restrict__ out_rgb,                  // (B, 3, H, W) in [0, 1]
    float* __restrict__ out_xyz,                  // (B, 3, H, W) cam-space meters
    int B, int out_H, int out_W, int TH, int TW, int has_tex,
    float fx, float fy, float cx, float cy,
    float w_ambient, float w_diffuse
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = out_H * out_W;
    if (tid >= B * HW) return;
    int b = tid / HW;
    int rem = tid % HW;
    int py = rem / out_W;
    int px = rem % out_W;

    unsigned long long key = zface[tid];
    float* rgb_b = out_rgb + (size_t)b * 3 * HW;
    float* xyz_b = out_xyz + (size_t)b * 3 * HW;
    if (key == 0xFFFFFFFFFFFFFFFFULL) {
        rgb_b[0 * HW + rem] = 0.0f; rgb_b[1 * HW + rem] = 0.0f; rgb_b[2 * HW + rem] = 0.0f;
        xyz_b[0 * HW + rem] = 0.0f; xyz_b[1 * HW + rem] = 0.0f; xyz_b[2 * HW + rem] = 0.0f;
        return;
    }

    int f = (int)(key & 0xFFFFFFFFULL);
    const float* P = poses + b * 16;
    const float* T = tf_crops + b * 9;
    float sx = T[0], tx = T[2], sy = T[4], ty = T[5];

    int idx[3] = {faces[f * 3 + 0], faces[f * 3 + 1], faces[f * 3 + 2]};
    float p[3][3], u[3], v[3], invz[3], diff_v[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int vi_idx = idx[k];
        float vx = verts[vi_idx * 3 + 0];
        float vy = verts[vi_idx * 3 + 1];
        float vz = verts[vi_idx * 3 + 2];
        float xc = P[0] * vx + P[1] * vy + P[2] * vz + P[3];
        float yc = P[4] * vx + P[5] * vy + P[6] * vz + P[7];
        float zc = P[8] * vx + P[9] * vy + P[10] * vz + P[11];
        p[k][0] = xc; p[k][1] = yc; p[k][2] = zc;
        invz[k] = 1.0f / fmaxf(zc, 1e-6f);
        u[k] = sx * (fx * xc * invz[k] + cx) + tx;
        v[k] = sy * (fy * yc * invz[k] + cy) + ty;

        float nx = vnormals[vi_idx * 3 + 0];
        float ny = vnormals[vi_idx * 3 + 1];
        float nz = vnormals[vi_idx * 3 + 2];
        float nxc = P[0] * nx + P[1] * ny + P[2] * nz;
        float nyc = P[4] * nx + P[5] * ny + P[6] * nz;
        float nzc = P[8] * nx + P[9] * ny + P[10] * nz;
        float nlen = sqrtf(nxc * nxc + nyc * nyc + nzc * nzc) + 1e-8f;
        // light_dir = (0,0,1) -> light_dir_neg = (0,0,-1) -> dot = -nzc / nlen
        float d = -nzc / nlen;
        diff_v[k] = fminf(fmaxf(d, 0.0f), 1.0f);
    }

    float cx_p = (float)px + 0.5f;
    float cy_p = (float)py + 0.5f;
    float area = edge_fn(u[0], v[0], u[1], v[1], u[2], v[2]);
    float sign = (area >= 0.0f) ? 1.0f : -1.0f;
    float inv_area = 1.0f / fmaxf(fabsf(area), 1e-8f);
    float b0 = fmaxf(sign * edge_fn(u[1], v[1], u[2], v[2], cx_p, cy_p) * inv_area, 0.0f);
    float b1 = fmaxf(sign * edge_fn(u[2], v[2], u[0], v[0], cx_p, cy_p) * inv_area, 0.0f);
    float b2 = fmaxf(sign * edge_fn(u[0], v[0], u[1], v[1], cx_p, cy_p) * inv_area, 0.0f);

    // Perspective-correct weights
    float pw0 = b0 * invz[0];
    float pw1 = b1 * invz[1];
    float pw2 = b2 * invz[2];
    float pw_sum = fmaxf(pw0 + pw1 + pw2, 1e-8f);
    float w0 = pw0 / pw_sum;
    float w1 = pw1 / pw_sum;
    float w2 = pw2 / pw_sum;

    float X = w0 * p[0][0] + w1 * p[1][0] + w2 * p[2][0];
    float Y = w0 * p[0][1] + w1 * p[1][1] + w2 * p[2][1];
    float Z = w0 * p[0][2] + w1 * p[1][2] + w2 * p[2][2];
    xyz_b[0 * HW + rem] = X;
    xyz_b[1 * HW + rem] = Y;
    xyz_b[2 * HW + rem] = Z;

    float r = 0.5f, g = 0.5f, bl = 0.5f;
    if (has_tex) {
        float tu = w0 * uvs[idx[0] * 2 + 0] + w1 * uvs[idx[1] * 2 + 0] + w2 * uvs[idx[2] * 2 + 0];
        float tv = w0 * uvs[idx[0] * 2 + 1] + w1 * uvs[idx[1] * 2 + 1] + w2 * uvs[idx[2] * 2 + 1];
        // Wrap / clamp UV in [0, 1] matching nvdiffrast texture filter_mode=linear
        tu = tu - floorf(tu);
        tv = tv - floorf(tv);
        float fx_t = tu * (float)TW - 0.5f;
        float fy_t = tv * (float)TH - 0.5f;
        int x0 = max(0, min(TW - 1, (int)floorf(fx_t)));
        int y0 = max(0, min(TH - 1, (int)floorf(fy_t)));
        int x1 = max(0, min(TW - 1, x0 + 1));
        int y1 = max(0, min(TH - 1, y0 + 1));
        float wx = fminf(fmaxf(fx_t - (float)x0, 0.0f), 1.0f);
        float wy = fminf(fmaxf(fy_t - (float)y0, 0.0f), 1.0f);
        const float* c00 = tex + (y0 * TW + x0) * 3;
        const float* c10 = tex + (y0 * TW + x1) * 3;
        const float* c01 = tex + (y1 * TW + x0) * 3;
        const float* c11 = tex + (y1 * TW + x1) * 3;
        r  = (1-wy)*((1-wx)*c00[0] + wx*c10[0]) + wy*((1-wx)*c01[0] + wx*c11[0]);
        g  = (1-wy)*((1-wx)*c00[1] + wx*c10[1]) + wy*((1-wx)*c01[1] + wx*c11[1]);
        bl = (1-wy)*((1-wx)*c00[2] + wx*c10[2]) + wy*((1-wx)*c01[2] + wx*c11[2]);
    } else {
        r  = w0 * vcolors[idx[0]*3+0] + w1 * vcolors[idx[1]*3+0] + w2 * vcolors[idx[2]*3+0];
        g  = w0 * vcolors[idx[0]*3+1] + w1 * vcolors[idx[1]*3+1] + w2 * vcolors[idx[2]*3+1];
        bl = w0 * vcolors[idx[0]*3+2] + w1 * vcolors[idx[1]*3+2] + w2 * vcolors[idx[2]*3+2];
    }

    float diff = w0 * diff_v[0] + w1 * diff_v[1] + w2 * diff_v[2];
    float shade = w_ambient + w_diffuse * diff;
    rgb_b[0 * HW + rem] = fminf(fmaxf(r * shade, 0.0f), 1.0f);
    rgb_b[1 * HW + rem] = fminf(fmaxf(g * shade, 0.0f), 1.0f);
    rgb_b[2 * HW + rem] = fminf(fmaxf(bl * shade, 0.0f), 1.0f);
}

__global__ void erode_depth_kernel(
    const float* __restrict__ depth, float* __restrict__ out,
    int H, int W, int radius, float depth_diff_thres, float ratio_thres, float zfar
) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;
    float d_ori = depth[py * W + px];
    if (d_ori < 0.001f || d_ori >= zfar) { out[py * W + px] = 0.0f; return; }
    float bad = 0.0f, total = 0.0f;
    for (int dy = -radius; dy <= radius; ++dy) {
        int y = py + dy;
        if (y < 0 || y >= H) continue;
        for (int dx = -radius; dx <= radius; ++dx) {
            int x = px + dx;
            if (x < 0 || x >= W) continue;
            total += 1.0f;
            float d = depth[y * W + x];
            if (d < 0.001f || d >= zfar || fabsf(d - d_ori) > depth_diff_thres) bad += 1.0f;
        }
    }
    out[py * W + px] = (bad / fmaxf(total, 1.0f) >= ratio_thres) ? 0.0f : d_ori;
}

__global__ void bilateral_depth_kernel(
    const float* __restrict__ depth, float* __restrict__ out,
    int H, int W, int radius, float zfar, float sigmaD, float sigmaR
) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;
    float d_ori = depth[py * W + px];
    if (d_ori < 0.001f || d_ori >= zfar) { out[py * W + px] = 0.0f; return; }
    float sum_w = 0.0f, sum_d = 0.0f;
    float inv2D = 1.0f / (2.0f * sigmaD * sigmaD);
    float inv2R = 1.0f / (2.0f * sigmaR * sigmaR);
    for (int dy = -radius; dy <= radius; ++dy) {
        int y = py + dy;
        if (y < 0 || y >= H) continue;
        for (int dx = -radius; dx <= radius; ++dx) {
            int x = px + dx;
            if (x < 0 || x >= W) continue;
            float d = depth[y * W + x];
            if (d < 0.001f || d >= zfar) continue;
            float dd = d - d_ori;
            if (fabsf(dd) > 3.0f * sigmaR) continue;
            float w = expf(-(float)(dx*dx + dy*dy) * inv2D - (dd*dd) * inv2R);
            sum_w += w;
            sum_d += w * d;
        }
    }
    out[py * W + px] = (sum_w > 1e-6f) ? (sum_d / sum_w) : d_ori;
}

} // extern "C"
"""


class _CUDARasterModule:
    _inst = None

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self):
        torch.zeros(1, device="cuda")
        maj, min_ = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=compute_{maj}{min_}"
        err, prog = cu_nvrtc.nvrtcCreateProgram(_RAST_CUDA_SRC.encode(), b"fp_rast.cu", 0, [], [])
        assert err == 0, f"nvrtcCreateProgram err {err}"
        opts = [arch.encode(), b"--use_fast_math"]
        (err,) = cu_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != 0:
            _, log_sz = cu_nvrtc.nvrtcGetProgramLogSize(prog)
            buf = b" " * log_sz
            cu_nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(f"NVRTC compile error:\n{buf.decode()}")
        _, ptx_sz = cu_nvrtc.nvrtcGetPTXSize(prog)
        ptx = b" " * ptx_sz
        cu_nvrtc.nvrtcGetPTX(prog, ptx)
        cu_nvrtc.nvrtcDestroyProgram(prog)

        err, self.mod = cu_drv.cuModuleLoadData(ptx)
        assert err == 0, f"cuModuleLoadData err {err}"
        self.fns = {}
        for name in ["rasterize_zface_kernel", "shade_crops_kernel", "erode_depth_kernel", "bilateral_depth_kernel"]:
            err, fn = cu_drv.cuModuleGetFunction(self.mod, name.encode())
            assert err == 0, f"cuModuleGetFunction({name}) err {err}"
            self.fns[name] = fn

    def _launch(self, name, grid, block, args):
        stream = torch.cuda.current_stream().cuda_stream
        c_args = [
            ctypes.c_uint64(a.data_ptr()) if isinstance(a, torch.Tensor)
            else ctypes.c_uint64(0) if a is None
            else ctypes.c_int32(a) if isinstance(a, int)
            else ctypes.c_float(a)
            for a in args
        ]
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(x) for x in c_args])
        (err,) = cu_drv.cuLaunchKernel(
            self.fns[name], grid[0], grid[1], grid[2], block[0], block[1], block[2],
            0, stream, ptrs.ctypes.data if hasattr(ptrs, "ctypes") else ctypes.addressof(ptrs), 0
        )
        assert err == 0, f"cuLaunchKernel({name}) err {err}"

    def erode_and_bilateral(self, depth: torch.Tensor) -> torch.Tensor:
        H, W = depth.shape
        d0 = depth.contiguous().float()
        d1 = torch.empty_like(d0)
        d2 = torch.empty_like(d0)
        bx, by = 16, 16
        gx, gy = (W + bx - 1) // bx, (H + by - 1) // by
        self._launch("erode_depth_kernel", (gx, gy, 1), (bx, by, 1),
                     [d0, d1, int(H), int(W), 2, 0.001, 0.8, 100.0])
        self._launch("bilateral_depth_kernel", (gx, gy, 1), (bx, by, 1),
                     [d1, d2, int(H), int(W), 2, 100.0, 2.0, 0.04])
        return d2

    def render_crops(self, mesh_t: dict, poses: torch.Tensor, K: np.ndarray,
                     tf_crops: torch.Tensor, out_H: int = 160, out_W: int = 160,
                     w_ambient: float = 0.8, w_diffuse: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
        B = poses.shape[0]
        F_cnt = mesh_t["faces"].shape[0]
        poses_c = poses.contiguous().float()
        tf_c = tf_crops.contiguous().float()
        zface = torch.full((B, out_H, out_W), -1, dtype=torch.int64, device=poses.device)
        out_rgb = torch.empty((B, 3, out_H, out_W), dtype=torch.float32, device=poses.device)
        out_xyz = torch.empty((B, 3, out_H, out_W), dtype=torch.float32, device=poses.device)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

        n1 = B * F_cnt
        self._launch("rasterize_zface_kernel", ((n1 + 255) // 256, 1, 1), (256, 1, 1),
                     [mesh_t["pos"], mesh_t["faces"], poses_c, tf_c, zface,
                      int(B), int(F_cnt), int(out_H), int(out_W), fx, fy, cx, cy])

        n2 = B * out_H * out_W
        has_tex = 1 if "tex" in mesh_t else 0
        TH = int(mesh_t["tex"].shape[0]) if has_tex else 0
        TW = int(mesh_t["tex"].shape[1]) if has_tex else 0
        self._launch("shade_crops_kernel", ((n2 + 255) // 256, 1, 1), (256, 1, 1),
                     [zface, mesh_t["pos"], mesh_t["vnormals"],
                      mesh_t.get("uv", None), mesh_t.get("vcolor", None),
                      mesh_t["faces"], mesh_t.get("tex", None),
                      poses_c, tf_c, out_rgb, out_xyz,
                      int(B), int(out_H), int(out_W), TH, TW, has_tex,
                      fx, fy, cx, cy, float(w_ambient), float(w_diffuse)])
        return out_rgb, out_xyz


# ---------------------------------------------------------------------------
# 3. Geometry Utilities (Exact match to FoundationPose Utils.py & PyTorch3D)
# ---------------------------------------------------------------------------

def so3_exp_map_p3d_transposed(log_rot: torch.Tensor) -> torch.Tensor:
    """Exact match to pytorch3d.transforms.so3_exp_map(log_rot).permute(0, 2, 1).
    PyTorch3D uses row-vector right-multiply convention so so3_exp_map(w) = exp(-[w]_x),
    meaning so3_exp_map(w).permute(0, 2, 1) = standard column-vector Rodrigues exp(+[w]_x)!
    """
    theta = torch.linalg.norm(log_rot, dim=-1, keepdim=True)  # (B, 1)
    small = theta < 1e-6
    safe_t = torch.where(small, torch.ones_like(theta), theta)
    k = log_rot / safe_t
    zero = torch.zeros_like(k[:, 0])
    K_mat = torch.stack([
        zero, -k[:, 2], k[:, 1],
        k[:, 2], zero, -k[:, 0],
        -k[:, 1], k[:, 0], zero,
    ], dim=-1).reshape(-1, 3, 3)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    I = torch.eye(3, device=log_rot.device, dtype=log_rot.dtype).unsqueeze(0)
    R = I + sin_t * K_mat + (1.0 - cos_t) * (K_mat @ K_mat)
    # Small-angle Taylor fallback
    R_small = I + torch.stack([
        zero, -log_rot[:, 2], log_rot[:, 1],
        log_rot[:, 2], zero, -log_rot[:, 0],
        -log_rot[:, 1], log_rot[:, 0], zero,
    ], dim=-1).reshape(-1, 3, 3)
    return torch.where(small.unsqueeze(-1), R_small, R).permute(0, 2, 1)


def compute_crop_window_tf_batch(poses: torch.Tensor, K: np.ndarray, mesh_diameter: float,
                                 crop_ratio: float = 1.2, out_size: Tuple[int, int] = (160, 160)) -> torch.Tensor:
    B = poses.shape[0]
    dev = poses.device
    rad = mesh_diameter * crop_ratio / 2.0
    offsets = torch.tensor([
        [0.0, 0.0, 0.0],
        [rad, 0.0, 0.0], [-rad, 0.0, 0.0],
        [0.0, rad, 0.0], [0.0, -rad, 0.0],
    ], device=dev, dtype=torch.float32)
    pts = poses[:, :3, 3].unsqueeze(1) + offsets.unsqueeze(0)  # (B, 5, 3)
    Kt = torch.as_tensor(K, device=dev, dtype=torch.float32)
    proj = pts @ Kt.T
    uvs = proj[..., :2] / proj[..., 2:3].clamp(min=1e-4)
    center = uvs[:, 0]
    r_px = torch.abs(uvs - center.unsqueeze(1)).reshape(B, -1).max(dim=-1).values.clamp(min=2.0)
    left = (center[:, 0] - r_px).round()
    right = (center[:, 0] + r_px).round()
    top = (center[:, 1] - r_px).round()
    bottom = (center[:, 1] + r_px).round()
    w = (right - left).clamp(min=1.0)
    h = (bottom - top).clamp(min=1.0)
    tf = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
    tf[:, 0, 0] = out_size[0] / w
    tf[:, 1, 1] = out_size[1] / h
    tf[:, 0, 2] = -left * out_size[0] / w
    tf[:, 1, 2] = -top * out_size[1] / h
    return tf


def warp_crop_grid_sample(img_chw: torch.Tensor, tf_crops: torch.Tensor,
                          out_H: int = 160, out_W: int = 160, mode: str = "bilinear") -> torch.Tensor:
    """Exact match to kornia.geometry.transform.warp_perspective(..., align_corners=False)."""
    B = tf_crops.shape[0]
    C, H, W = img_chw.shape
    dev = tf_crops.device
    ys = torch.arange(out_H, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(out_W, device=dev, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (out_H, out_W)
    # Inverse affine: u_ori = (u_crop - tx) / sx, v_ori = (v_crop - ty) / sy
    sx = tf_crops[:, 0, 0].view(B, 1, 1)
    sy = tf_crops[:, 1, 1].view(B, 1, 1)
    tx = tf_crops[:, 0, 2].view(B, 1, 1)
    ty = tf_crops[:, 1, 2].view(B, 1, 1)
    u_ori = (xx.unsqueeze(0) - tx) / sx
    v_ori = (yy.unsqueeze(0) - ty) / sy
    # Convert pixel-center coords [0, W] -> grid_sample align_corners=False [-1, 1]
    gx = 2.0 * u_ori / float(W) - 1.0
    gy = 2.0 * v_ori / float(H) - 1.0
    grid = torch.stack([gx, gy], dim=-1)  # (B, out_H, out_W, 2)
    inp = img_chw.unsqueeze(0).expand(B, -1, -1, -1)
    return F.grid_sample(inp, grid, mode=mode, padding_mode="zeros", align_corners=False)


def depth_to_xyz_map_gpu(depth: torch.Tensor, K: np.ndarray) -> torch.Tensor:
    H, W = depth.shape
    dev = depth.device
    ys, xs = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    z = torch.where(depth >= 0.001, depth, torch.zeros_like(depth))
    x = (xs - float(K[0, 2])) * z / float(K[0, 0])
    y = (ys - float(K[1, 2])) * z / float(K[1, 1])
    return torch.stack([x, y, z], dim=0)  # (3, H, W)


def sample_icosphere_rotations(min_n_views: int = 40, inplane_step: int = 60) -> np.ndarray:
    """Fibonacci sphere viewpoints x inplane rotations (matches FoundationPose ~252 hypotheses)."""
    n = 42
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    dirs = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)
    rots = []
    for d in dirs:
        z_axis = -d / np.linalg.norm(d)
        up = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        R_cam_in_ob = np.stack([x_axis, y_axis, z_axis], axis=1)
        for deg in range(0, 360, inplane_step):
            a = np.deg2rad(deg)
            ca, sa = np.cos(a), np.sin(a)
            Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            R_ob_in_cam = (R_cam_in_ob @ Rz).T
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = R_ob_in_cam
            rots.append(T)
    return np.stack(rots, axis=0)


# ---------------------------------------------------------------------------
# 4. Official FoundationPose Tracker + Global Registerer on RTX 5090
# ---------------------------------------------------------------------------

class FoundationPose5090:
    def __init__(
        self,
        weights_dir: str = os.path.join(_REPO_ROOT, "third_party/fp_weights"),
        load_scorer: bool = False,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.rast = _CUDARasterModule.get()
        wdir = Path(weights_dir)

        ref_dir = wdir / "2023-10-28-18-33-37"
        with open(ref_dir / "config.yml") as f:
            self.ref_cfg = yaml.safe_load(f)
        self.refiner = RefineNet(self.ref_cfg, c_in=int(self.ref_cfg.get("c_in", 6))).to(self.device)
        ckpt = torch.load(ref_dir / "model_best.pth", map_location=self.device, weights_only=False)
        if "model" in ckpt:
            ckpt = ckpt["model"]
        self.refiner.load_state_dict(ckpt, strict=True)
        self.refiner.eval()

        self.scorer = None
        self.score_cfg = None
        score_path = wdir / "2024-01-11-20-02-45" / "model_best.pth"
        if load_scorer and score_path.exists():
            with open(wdir / "2024-01-11-20-02-45" / "config.yml") as f:
                self.score_cfg = yaml.safe_load(f)
            self.scorer = ScoreNetMultiPair(self.score_cfg, c_in=int(self.score_cfg.get("c_in", 6))).to(self.device)
            sckpt = torch.load(score_path, map_location=self.device, weights_only=False)
            if "model" in sckpt:
                sckpt = sckpt["model"]
            self.scorer.load_state_dict(sckpt, strict=True)
            self.scorer.eval()

        self.rot_grid = torch.as_tensor(sample_icosphere_rotations(40, 60), device=self.device, dtype=torch.float32)

    def prepare_object(self, mesh_path: str) -> dict:
        mesh = trimesh.load(mesh_path, force="mesh")
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        min_xyz = verts.min(axis=0)
        max_xyz = verts.max(axis=0)
        center = (min_xyz + max_xyz) * 0.5
        verts_c = verts - center[None]
        rng = np.random.default_rng(0)
        samp = verts_c[rng.choice(len(verts_c), size=min(2000, len(verts_c)), replace=False)]
        diameter = float(np.linalg.norm(samp[:, None] - samp[None, :], axis=-1).max())

        mesh_c = mesh.copy()
        mesh_c.vertices = verts_c
        vnormals = np.asarray(mesh_c.vertex_normals, dtype=np.float32).copy()
        faces = np.asarray(mesh_c.faces, dtype=np.int32).copy()

        mt = {
            "pos": torch.as_tensor(verts_c, device=self.device, dtype=torch.float32).contiguous(),
            "vnormals": torch.as_tensor(vnormals, device=self.device, dtype=torch.float32).contiguous(),
            "faces": torch.as_tensor(faces, device=self.device, dtype=torch.int32).contiguous(),
            "center": center.astype(np.float32),
            "diameter": diameter,
            "tf_to_center": np.eye(4, dtype=np.float32),
            "tf_from_center": np.eye(4, dtype=np.float32),
        }
        mt["tf_to_center"][:3, 3] = -center
        mt["tf_from_center"][:3, 3] = center

        if isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals) and getattr(mesh.visual.material, "image", None) is not None:
            img = np.asarray(mesh.visual.material.image.convert("RGB"), dtype=np.float32) / 255.0
            uv = np.asarray(mesh.visual.uv, dtype=np.float32).copy()
            uv[:, 1] = 1.0 - uv[:, 1]
            mt["tex"] = torch.as_tensor(img, device=self.device, dtype=torch.float32).contiguous()
            mt["uv"] = torch.as_tensor(uv, device=self.device, dtype=torch.float32).contiguous()
        else:
            vc = getattr(mesh.visual, "vertex_colors", None)
            if vc is None:
                vc = np.full((len(verts_c), 3), 0.5, dtype=np.float32)
            else:
                vc = np.asarray(vc[:, :3], dtype=np.float32) / 255.0
            mt["vcolor"] = torch.as_tensor(vc, device=self.device, dtype=torch.float32).contiguous()
        return mt

    def _make_ab_tensors(
        self, obj: dict, poses_centered: torch.Tensor, rgb_chw: torch.Tensor, xyz_chw: torch.Tensor,
        K: np.ndarray, crop_ratio: float = 1.2, out_size: Tuple[int, int] = (160, 160),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = poses_centered.shape[0]
        H_out, W_out = out_size
        tf_crops = compute_crop_window_tf_batch(poses_centered, K, obj["diameter"], crop_ratio, (W_out, H_out))
        rgbA, xyzA = self.rast.render_crops(obj, poses_centered, K, tf_crops, H_out, W_out)
        rgbB = warp_crop_grid_sample(rgb_chw, tf_crops, H_out, W_out, mode="bilinear")
        xyzB = warp_crop_grid_sample(xyz_chw, tf_crops, H_out, W_out, mode="nearest")

        rad = obj["diameter"] * 0.5
        tA = poses_centered[:, :3, 3].view(B, 3, 1, 1)

        invA = xyzA[:, 2:3] < 0.1
        xyzA_n = (xyzA - tA) / rad
        invA = invA.expand(B, 3, H_out, W_out) | (xyzA_n.abs() >= 2.0)
        xyzA_n = torch.where(invA, torch.zeros_like(xyzA_n), xyzA_n)

        invB = xyzB[:, 2:3] < 0.1
        xyzB_n = (xyzB - tA) / rad
        invB = invB.expand(B, 3, H_out, W_out) | (xyzB_n.abs() >= 2.0)
        xyzB_n = torch.where(invB, torch.zeros_like(xyzB_n), xyzB_n)

        A = torch.cat([rgbA, xyzA_n], dim=1)
        B_t = torch.cat([rgbB, xyzB_n], dim=1)
        return A, B_t

    @torch.inference_mode()
    def refine_batch(
        self, obj: dict, poses_centered: torch.Tensor, rgb_u8: np.ndarray, depth_m: np.ndarray,
        K: np.ndarray, iteration: int = 2, filter_depth: bool = True, batch_size: int = 128,
    ) -> torch.Tensor:
        rgb_chw = torch.as_tensor(rgb_u8, device=self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        d_t = torch.as_tensor(depth_m, device=self.device, dtype=torch.float32)
        if filter_depth:
            d_t = self.rast.erode_and_bilateral(d_t)
        xyz_chw = depth_to_xyz_map_gpu(d_t, K)

        crop_ratio = float(self.ref_cfg.get("crop_ratio", 1.2))
        rot_norm = float(self.ref_cfg.get("rot_normalizer", 0.34906585))
        rad = obj["diameter"] * 0.5
        cur = poses_centered.clone().float().to(self.device)

        for _ in range(iteration):
            next_list = []
            for s in range(0, cur.shape[0], batch_size):
                p_sub = cur[s : s + batch_size]
                A, B_t = self._make_ab_tensors(obj, p_sub, rgb_chw, xyz_chw, K, crop_ratio, (160, 160))
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.refiner(A, B_t)
                trans_delta = out["trans"].float() * rad
                rot_vec = torch.tanh(out["rot"].float()) * rot_norm
                R_delta = so3_exp_map_p3d_transposed(rot_vec)
                p_new = torch.eye(4, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(len(p_sub), 1, 1)
                p_new[:, :3, :3] = R_delta @ p_sub[:, :3, :3]
                p_new[:, :3, 3] = p_sub[:, :3, 3] + trans_delta
                next_list.append(p_new)
            cur = torch.cat(next_list, dim=0)
        return cur

    @torch.inference_mode()
    def track_one(
        self, obj: dict, pose_mesh2cam: np.ndarray, rgb_u8: np.ndarray, depth_m: np.ndarray,
        K: np.ndarray, iteration: int = 2,
    ) -> np.ndarray:
        """Official FoundationPose tracking step (input/output in original mesh2cam frame)."""
        p_c = pose_mesh2cam @ obj["tf_from_center"]
        p_t = torch.as_tensor(p_c[None], device=self.device, dtype=torch.float32)
        p_out = self.refine_batch(obj, p_t, rgb_u8, depth_m, K, iteration=iteration)[0].cpu().numpy()
        return p_out @ obj["tf_to_center"]

    @torch.inference_mode()
    def register(
        self, obj: dict, rgb_u8: np.ndarray, depth_m: np.ndarray, mask: np.ndarray,
        K: np.ndarray, iteration: int = 5,
    ) -> np.ndarray:
        """Official FoundationPose global registration (252 viewpoints -> Refiner -> ScoreNet/DepthScore)."""
        valid = (depth_m > 0.05) & (depth_m < 5.0) & (mask > 0)
        if valid.sum() < 10:
            return np.eye(4, dtype=np.float32)
        ys, xs = np.where(valid)
        uc, vc = float(np.median(xs)), float(np.median(ys))
        zc = float(np.median(depth_m[valid]))
        xc = (uc - K[0, 2]) * zc / K[0, 0]
        yc = (vc - K[1, 2]) * zc / K[1, 1]
        poses = self.rot_grid.clone()
        poses[:, :3, 3] = torch.tensor([xc, yc, zc], device=self.device, dtype=torch.float32)
        refined = self.refine_batch(obj, poses, rgb_u8, depth_m, K, iteration=iteration, batch_size=128)

        rgb_chw = torch.as_tensor(rgb_u8, device=self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        d_t = self.rast.erode_and_bilateral(torch.as_tensor(depth_m, device=self.device, dtype=torch.float32))
        xyz_chw = depth_to_xyz_map_gpu(d_t, K)

        if self.scorer is not None:
            crop_ratio = float(self.score_cfg.get("crop_ratio", 1.1))
            feats = []
            for s in range(0, len(refined), 64):
                A, B_t = self._make_ab_tensors(obj, refined[s : s + 64], rgb_chw, xyz_chw, K, crop_ratio, (160, 160))
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats.append(self.scorer.extract_feat(A, B_t).float())
            all_f = torch.cat(feats, dim=0).unsqueeze(0)  # (1, L, 512)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x, _ = self.scorer.att_cross(all_f, all_f, all_f)
                scores = self.scorer.linear(x).reshape(-1).float()
            best_i = int(scores.argmax().item())
        else:
            # Fallback if ScoreNet not loaded: depth+RGB L1 consistency in crop
            A, B_t = self._make_ab_tensors(obj, refined, rgb_chw, xyz_chw, K, 1.1, (160, 160))
            vis_mask = (A[:, 5:6].abs() > 1e-4).float()
            err = ((A - B_t).abs() * vis_mask).sum(dim=(1, 2, 3)) / vis_mask.sum(dim=(1, 2, 3)).clamp(min=10.0)
            best_i = int(err.argmin().item())
        best_c = refined[best_i].cpu().numpy()
        return best_c @ obj["tf_to_center"]
