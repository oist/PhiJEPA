# Copyright (c) 2026 Okinawa Institute of Science and Technology Graduate University. All rights reserved.
# PhiJEPA Non-commercial License: non-commercial use only. See the LICENSE file.
"""Vision Transformer building blocks.

Parameter names follow the common PyTorch ViT layout (``patch_embed.proj``, ``cls_token``, ``pos_embed``,
``blocks.{i}.norm1 / attn.qkv / attn.proj / norm2 / mlp.fc1 / mlp.fc2``, ``norm``), so that an exported
encoder state dict can be loaded into most ViT implementations.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LN_EPS = 1e-6


def sincos_pos_embed(dim, grid_size, with_cls=True):
    """Fixed 2-D sine-cosine position embedding, [grid_size**2 (+1), dim].

    The first half of the channels encodes the column index and the second half the row index; each half is
    [sin(p * w_k), cos(p * w_k)] with w_k = 10000 ** (-k / (dim / 4)), k = 0 .. dim/4 - 1. Computed in float64.
    With ``with_cls`` a zero row is prepended for the [CLS] token.
    """
    assert dim % 4 == 0
    quarter = dim // 4
    freqs = 1.0 / 10000 ** (np.arange(quarter, dtype=np.float64) / quarter)
    rows, cols = np.meshgrid(np.arange(grid_size, dtype=np.float64), np.arange(grid_size, dtype=np.float64),
                             indexing='ij')

    def encode(pos):
        angles = pos.reshape(-1)[:, None] * freqs[None, :]
        return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)

    emb = np.concatenate([encode(cols), encode(rows)], axis=1)
    if with_cls:
        emb = np.concatenate([np.zeros((1, dim)), emb], axis=0)
    return torch.from_numpy(emb).float()


def resize_pos_embed(pos_embed, grid_hw, num_prefix=1):
    """Bicubic resize of the patch part of a [1, num_prefix + n*n, D] position embedding to grid_hw."""
    prefix, grid = pos_embed[:, :num_prefix], pos_embed[:, num_prefix:]
    n = int(math.isqrt(grid.shape[1]))
    if (n, n) == tuple(grid_hw):
        return pos_embed
    grid = grid.reshape(1, n, n, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=tuple(grid_hw), mode='bicubic', align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, grid_hw[0] * grid_hw[1], -1)
    return torch.cat([prefix, grid], dim=1)


class PatchEmbed(nn.Module):
    """Non-overlapping patches -> tokens, [B, C, H, W] -> [B, (H/p)(W/p), D]."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def _split_heads(x, num_heads):
    b, n, d = x.shape
    return x.reshape(b, n, num_heads, d // num_heads).transpose(1, 2)


def _merge_heads(x):
    b, h, n, hd = x.shape
    return x.transpose(1, 2).reshape(b, n, h * hd)


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=self.scale)
        return self.proj(_merge_heads(out))


class CrossAttention(nn.Module):
    """Queries from x, keys and values from a second sequence."""

    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context):
        b, m, d = context.shape
        kv = self.kv(context).reshape(b, m, 2, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
        q = _split_heads(self.q(x), self.num_heads)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1], scale=self.scale)
        return self.proj(_merge_heads(out))


class Block(nn.Module):
    """Pre-norm transformer block: x + attn(norm1(x)), then x + mlp(norm2(x))."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=LN_EPS)
        self.attn = SelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=LN_EPS)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    """ViT encoder with a [CLS] token and a fixed sine-cosine position embedding (no classification head)."""

    def __init__(self, img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(sincos_pos_embed(embed_dim, self.patch_embed.grid_size)[None],
                                      requires_grad=False)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=LN_EPS)

    def patch_tokens(self, imgs):
        """Patch tokens with their position embedding, [B, L, D] (input at the training resolution)."""
        return self.patch_embed(imgs) + self.pos_embed[:, 1:, :]

    def cls_with_pos(self, batch_size):
        return (self.cls_token + self.pos_embed[:, :1, :]).expand(batch_size, -1, -1)

    def run_blocks(self, tokens, num_blocks=None, checkpointing=False):
        blocks = self.blocks if num_blocks is None else self.blocks[:num_blocks]
        for blk in blocks:
            if checkpointing and self.training:
                tokens = torch.utils.checkpoint.checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
        return self.norm(tokens)

    def forward(self, imgs):
        """Full image at the training resolution -> [B, 1 + L, D] ([CLS] first), after the final LayerNorm."""
        tokens = self.patch_tokens(imgs)
        return self.run_blocks(torch.cat([self.cls_with_pos(tokens.shape[0]), tokens], dim=1))

    @torch.no_grad()
    def features(self, imgs, num_blocks=None):
        """Patch tokens at any input size (position embedding resized bicubically), [B, L, D].
        num_blocks: use the first num_blocks blocks (then the final LayerNorm); None: all blocks."""
        p = self.patch_embed.patch_size
        grid = (imgs.shape[-2] // p, imgs.shape[-1] // p)
        pos = resize_pos_embed(self.pos_embed, grid)
        tokens = self.patch_embed(imgs) + pos[:, 1:]
        cls = (self.cls_token + pos[:, :1]).expand(tokens.shape[0], -1, -1)
        return self.run_blocks(torch.cat([cls, tokens], dim=1), num_blocks)[:, 1:]


ARCHS = {
    'vit_small_patch16': dict(patch_size=16, embed_dim=384, depth=12, num_heads=6),
    'vit_base_patch16': dict(patch_size=16, embed_dim=768, depth=12, num_heads=12),
    'vit_large_patch16': dict(patch_size=16, embed_dim=1024, depth=24, num_heads=16),
    'vit_huge_patch16': dict(patch_size=16, embed_dim=1280, depth=32, num_heads=16),
}
