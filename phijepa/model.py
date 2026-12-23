# Copyright (c) 2026 Okinawa Institute of Science and Technology Graduate University. All rights reserved.
# PhiJEPA Non-commercial License: non-commercial use only. See the LICENSE file.
"""PhiJEPA and Simple I-JEPA.

Simple I-JEPA: a student ViT encodes a sparse random context (25% of the patches); a predictor predicts, at the
target positions, the tokens of an EMA teacher that sees the full image. The targets are one random square
block plus the scattered patches that are neither context nor in an excluded set of the same size as the
context (98 of 196 patches at the default ratio).

PhiJEPA adds photometric corruption and a second prediction stage:

* the student sees the image under a random photometric corruption a1 (applied with probability ``corrupt_p``);
* CA3 (the predictor) predicts the teacher's tokens of the image under an independent corruption a2
  (``ca3_target='indep'``);
* CA1, a token-wise MLP on the CA3 output, predicts the teacher's tokens of the clean image (weight ``ca1_weight``).

Loss = CA3 cosine loss + ca1_weight * CA1 cosine loss, both averaged over the target positions of the batch.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .corruption import photometric_corruption
from .vit import ARCHS, LN_EPS, Block, CrossAttention, Mlp, SelfAttention, VisionTransformer, sincos_pos_embed


def cosine_distance(pred, target):
    """2 - 2 cos(pred, target) per token, in fp32: [B, L, D] x [B, L, D] -> [B, L]."""
    p = F.normalize(pred.float(), dim=-1, eps=1e-6)
    t = F.normalize(target.float(), dim=-1, eps=1e-6)
    return 2 - 2 * (p * t).sum(dim=-1).clamp(-1.0, 1.0)


class PredictorBlock(nn.Module):
    """Cross-attention of the queries to a fixed context sequence, self-attention, MLP (pre-norm, residual).

    The block runs in fp32 even under bf16 autocast (the encoders run in bf16)."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim, eps=LN_EPS)
        self.norm_ctx = nn.LayerNorm(dim, eps=LN_EPS)
        self.cross_attn = CrossAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim, eps=LN_EPS)
        self.attn = SelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=LN_EPS)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x, context):
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = self.cross_attn(self.norm_q(x.float()), self.norm_ctx(context.float()))
        x = x + y.to(x.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = self.attn(self.norm1(x).float())
        x = x + y.to(x.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = self.mlp(self.norm2(x).float())
        return x + y.to(x.dtype)


class Predictor(nn.Module):
    """CA3. Input: the student's [CLS] + context tokens; output: one prediction per patch position.

    The context tokens are mapped by two linear layers, placed at their positions, the other positions are
    filled with a learned mask token, and the position embedding is added. Every block cross-attends to this
    initial sequence and self-attends over the current one."""

    def __init__(self, embed_dim, pred_dim, depth, num_heads, num_patches, grid_size, mlp_ratio=4.0):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, pred_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_embed = nn.Parameter(sincos_pos_embed(pred_dim, grid_size)[None], requires_grad=False)
        self.blocks = nn.ModuleList([PredictorBlock(pred_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim, eps=LN_EPS)
        self.num_patches = num_patches

    def forward(self, h, ctx_idx):
        """h: [B, 1 + k, D] ([CLS] + context tokens), ctx_idx: [B, k] patch index of each context token
        -> [B, L, pred_dim] predictions for all L patch positions."""
        x = self.embed[1](self.embed[0](h))
        b, _, d = x.shape
        # under bf16 autocast x is bf16 and the mask token fp32: the sequence is built in the promoted dtype
        dtype = torch.promote_types(x.dtype, self.mask_token.dtype)
        seq = self.mask_token.to(dtype).expand(b, self.num_patches, d).clone()
        seq.scatter_(1, ctx_idx.unsqueeze(-1).expand(-1, -1, d), x[:, 1:].to(dtype))
        x = torch.cat([x[:, :1], seq], dim=1) + self.pos_embed
        context = x
        for blk in self.blocks:
            x = blk(x, context)
        return self.norm(x)[:, 1:]


def sample_masks(batch_size, grid_size, context_ratio, device):
    """Context and target patches of Simple I-JEPA.

    A random square of L - 2k patches (rounded down to a square; k = context size) is a target in every
    image. The other patches are put in random order: the first k form the context, the next k are excluded
    (neither context nor target), the rest are targets. Returns ctx_idx [B, k] (long) and target [B, L] (float,
    1 = target)."""
    L = grid_size * grid_size
    k = int(L * context_ratio)
    side = max(1, int((L - 2 * k) ** 0.5))
    top = torch.randint(0, grid_size - side + 1, (batch_size, 1, 1), device=device)
    left = torch.randint(0, grid_size - side + 1, (batch_size, 1, 1), device=device)
    r = torch.arange(grid_size, device=device).view(1, -1, 1)
    c = torch.arange(grid_size, device=device).view(1, 1, -1)
    in_block = ((r >= top) & (r < top + side) & (c >= left) & (c < left + side)).reshape(batch_size, L)
    order = torch.argsort(torch.rand(batch_size, L, device=device) + in_block.float(), dim=1)
    target = torch.ones(batch_size, L, device=device)
    target.scatter_(1, order[:, :2 * k], 0.0)
    return order[:, :k], target


class PhiJEPA(nn.Module):
    """PhiJEPA (``corrupt_p > 0``, ``ca1=True``) and Simple I-JEPA (``corrupt_p = 0``, ``ca1=False``).

    Args:
        arch: one of ``vit.ARCHS``.
        pred_depth: number of predictor blocks (ViT-B: 1, ViT-L / ViT-H: 4).
        pred_num_heads: attention heads of the predictor (default: 16, ViT-S: 6).
        context_ratio: fraction of patches in the context (0.25).
        corrupt_p: probability that a view is corrupted.
        ca3_target: teacher view of CA3: ``'indep'`` (independent corruption, PhiJEPA), ``'same'`` (the
            student's corrupted image) or ``'clean'``.
        ca1: add the CA1 head (clean-image targets).
        ca1_weight: weight of the CA1 loss (lambda).
        ca1_positions: ``'target'`` (default) or ``'context'`` (ablation: CA1 at the visible positions).
    """

    def __init__(self, arch='vit_base_patch16', img_size=224, pred_depth=1, pred_num_heads=None,
                 context_ratio=0.25, corrupt_p=1.0, ca3_target='indep', ca1=True, ca1_weight=0.5,
                 ca1_hidden=2048, ca1_positions='target'):
        super().__init__()
        assert ca3_target in ('indep', 'same', 'clean'), ca3_target
        assert ca1_positions in ('target', 'context'), ca1_positions
        assert not (ca1 and ca1_positions == 'target' and ca3_target == 'clean'), \
            "CA1 at the target positions needs a corrupted CA3 target"
        cfg = ARCHS[arch]
        dim = cfg['embed_dim']
        if pred_num_heads is None:  # 16 predictor heads (ViT-B/L/H); ViT-S uses its own 6
            pred_num_heads = 16 if dim >= 768 else cfg['num_heads']
        self.encoder = VisionTransformer(img_size=img_size, **cfg)
        grid = self.encoder.patch_embed.grid_size
        self.predictor = Predictor(dim, dim, pred_depth, pred_num_heads, grid * grid, grid)
        self.ca1 = nn.Sequential(nn.Linear(dim, ca1_hidden), nn.GELU(), nn.Linear(ca1_hidden, dim)) if ca1 else None
        self.context_ratio = context_ratio
        self.corrupt_p = corrupt_p
        self.ca3_target = ca3_target
        self.ca1_weight = ca1_weight
        self.ca1_positions = ca1_positions
        self.grad_checkpointing = False
        self.logs = {}
        self._init_weights()
        self.teacher = copy.deepcopy(self.encoder)
        self.teacher.requires_grad_(False)
        self.teacher.eval()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        w = self.encoder.patch_embed.proj.weight
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.normal_(self.encoder.cls_token, std=0.02)
        nn.init.normal_(self.predictor.mask_token, std=0.02)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum):
        """teacher <- momentum * teacher + (1 - momentum) * student encoder."""
        student = dict(self.encoder.named_parameters())
        t_params, s_params = [], []
        for name, p in self.teacher.named_parameters():
            t_params.append(p.data)
            s_params.append(student[name].data)
        torch._foreach_mul_(t_params, momentum)
        torch._foreach_add_(t_params, s_params, alpha=1 - momentum)

    def corrupt(self, imgs):
        return photometric_corruption(imgs, self.corrupt_p)

    def forward(self, imgs):
        """imgs: ImageNet-normalised [B, 3, H, W] -> scalar loss."""
        clean = imgs
        corrupting = self.corrupt_p > 0 and self.training
        student_in = self.corrupt(imgs) if corrupting else imgs

        # student on the context
        tokens = self.encoder.patch_tokens(student_in)
        b, L, d = tokens.shape
        ctx_idx, target = sample_masks(b, self.encoder.patch_embed.grid_size, self.context_ratio, imgs.device)
        ctx = torch.gather(tokens, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, d))
        h = self.encoder.run_blocks(torch.cat([self.encoder.cls_with_pos(b), ctx], dim=1),
                                    checkpointing=self.grad_checkpointing)

        # teacher targets
        with torch.no_grad():
            if self.ca3_target == 'clean':
                t_in = clean
            elif self.ca3_target == 'indep' and corrupting:
                t_in = self.corrupt(clean)
            else:
                t_in = student_in
            t_ca3 = self.teacher(t_in)[:, 1:]
            if self.ca1 is not None:
                t_clean = t_ca3 if t_in is clean else self.teacher(clean)[:, 1:]

        # CA3
        pred = self.predictor(h, ctx_idx)
        n_tgt = target.sum().clamp_min(1.0)
        loss = (cosine_distance(pred, t_ca3) * target).sum() / n_tgt
        self.logs = {'loss_ca3': loss.detach()}

        # CA1
        if self.ca1 is not None:
            if self.ca1_positions == 'context':
                w = torch.zeros(b, L, device=imgs.device).scatter_(1, ctx_idx, 1.0)
                n_w = w.sum().clamp_min(1.0)
            else:
                w, n_w = target, n_tgt
            loss_ca1 = (cosine_distance(self.ca1(pred).float(), t_clean.float()) * w).sum() / n_w
            self.logs['loss_ca1'] = loss_ca1.detach()
            loss = loss + self.ca1_weight * loss_ca1
        return loss


def build_model(arch, **kwargs):
    return PhiJEPA(arch=arch, **kwargs)
