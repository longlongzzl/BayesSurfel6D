"""Zero-dependency, strict=True PyTorch 2.10 FlashAttention FP16 DINOv2-ViT-S/14 extractor.
Loads official Meta dinov2_vits14_pretrain.pth directly without timm/xformers/torchvision."""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_WEIGHTS = os.path.join(_REPO_ROOT, "weights/dinov2_vits14_pretrain.pth")


class PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int = 384, patch_size: int = 14) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # (B, C, Hp, Wp)
        return x.flatten(2).transpose(1, 2)  # (B, N, C)


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, dim * 4)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DINOv2ViTS14(nn.Module):
    """Exact Meta DINOv2-ViT-S/14 architecture with FlashAttention SDPA."""

    def __init__(self, embed_dim: int = 384, depth: int = 12, num_heads: int = 6) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = 14
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1370, embed_dim))  # 1 + 37*37
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.patch_embed = PatchEmbed(embed_dim, 14)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self._pos_cache: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}

    def _interp_pos_embed(self, Hp: int, Wp: int, dtype: torch.dtype) -> torch.Tensor:
        key = (Hp, Wp, dtype)
        if key in self._pos_cache:
            return self._pos_cache[key]
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:].reshape(1, 37, 37, self.embed_dim).permute(0, 3, 1, 2).float()
        patch_pos = F.interpolate(patch_pos, size=(Hp, Wp), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, Hp * Wp, self.embed_dim).to(dtype)
        out = torch.cat([cls_pos.to(dtype), patch_pos], dim=1)
        self._pos_cache[key] = out
        return out

    @torch.no_grad()
    def forward_patch_tokens(self, rgb_hwc: torch.Tensor, target_h: int = 336, target_w: int = 448) -> tuple[torch.Tensor, float, float]:
        """Input: rgb_hwc (H, W, 3) in [0, 1] on GPU.
        Returns: L2-normalized dense patch tokens (Hp, Wp, 384) float16 + (scale_x, scale_y) from image px -> patch grid.
        """
        H, W, _ = rgb_hwc.shape
        x = rgb_hwc.permute(2, 0, 1).unsqueeze(0).float()
        if H != target_h or W != target_w:
            x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device)[None, :, None, None]
        x = ((x - mean) / std).half()

        Hp, Wp = target_h // 14, target_w // 14
        tok = self.patch_embed(x)
        cls = self.cls_token.to(tok.dtype).expand(1, -1, -1)
        x = torch.cat([cls, tok], dim=1) + self._interp_pos_embed(Hp, Wp, tok.dtype)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        patches = F.normalize(x[0, 1:].view(Hp, Wp, self.embed_dim), dim=-1, eps=1e-6)
        return patches, Wp / float(W), Hp / float(H)


def load_dinov2_vits14(weights_path: str = DEFAULT_WEIGHTS, device: str = "cuda") -> DINOv2ViTS14:
    model = DINOv2ViTS14()
    sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.to(device).half().eval()


if __name__ == "__main__":
    import time
    model = load_dinov2_vits14()
    img = torch.rand((480, 640, 3), device="cuda")
    for _ in range(5):
        out, sx, sy = model.forward_patch_tokens(img, 336, 448)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(50):
        out, sx, sy = model.forward_patch_tokens(img, 336, 448)
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / 50.0
    print(f"Official DINOv2-ViT-S/14 (strict=True, FP16 FlashAttention) @ 336x448 -> {tuple(out.shape)} in {ms:.3f} ms ({1000/ms:.0f} FPS) on RTX 5090!")
