# Copyright (c) 2026 Okinawa Institute of Science and Technology Graduate University. All rights reserved.
# PhiJEPA Non-commercial License: non-commercial use only. See the LICENSE file.
"""Checkpoint helpers: load encoders for evaluation and convert checkpoints of the earlier research code."""

import re

import torch

from .vit import ARCHS, VisionTransformer, resize_pos_embed

# earlier research code (the "SiamJEPA" code base) -> this package
_LEGACY_RENAMES = [
    (r'^ema_model\.', 'teacher.'),
    (r'^mask_token$', 'predictor.mask_token'),
    (r'^decoder_pos_embed$', 'predictor.pos_embed'),
    (r'^ca3\.0\.', 'predictor.embed.0.'),
    (r'^decoder_embed_deter\.', 'predictor.embed.1.'),
    (r'^decoder_norm\.', 'predictor.norm.'),
    (r'^decoder_blocks\.(\d+)\.norm1\.', r'predictor.blocks.\1.norm_q.'),
    (r'^decoder_blocks\.(\d+)\.norm_kv1\.', r'predictor.blocks.\1.norm_ctx.'),
    (r'^decoder_blocks\.(\d+)\.cattn\.', r'predictor.blocks.\1.cross_attn.'),
    (r'^decoder_blocks\.(\d+)\.norm3\.', r'predictor.blocks.\1.norm1.'),
    (r'^decoder_blocks\.(\d+)\.attn\.', r'predictor.blocks.\1.attn.'),
    (r'^decoder_blocks\.(\d+)\.norm4\.', r'predictor.blocks.\1.norm2.'),
    (r'^decoder_blocks\.(\d+)\.mlp2\.', r'predictor.blocks.\1.mlp.'),
    (r'^denoise_mlp\.', 'ca1.'),
    (r'^(patch_embed|cls_token|pos_embed|blocks|norm)\b', r'encoder.\1'),
]
# modules of the earlier code that PhiJEPA does not use (latent variable of SiamJEPA, unused heads)
_LEGACY_UNUSED = ('decoder_embed_stoch', 'to_posterior', 'to_prior', 'projector', 'cls_head', 'decoder_embed',
                  'decoder_pred', 'decoder_pred_latent', 'decoder_embed_mae')
_ENCODER_KEYS = ('patch_embed', 'cls_token', 'pos_embed', 'blocks', 'norm')


def is_legacy(state_dict):
    return any(k.startswith('decoder_blocks.') or k.startswith('ema_model.') for k in state_dict)


def convert_legacy_state_dict(state_dict):
    """State dict of the earlier research code -> state dict of ``phijepa.model.PhiJEPA``."""
    out = {}
    for k, v in state_dict.items():
        name = k[len('ema_model.'):] if k.startswith('ema_model.') else k
        root = name.split('.')[0]
        if root in _LEGACY_UNUSED:
            continue
        if k.startswith('ema_model.') and root not in _ENCODER_KEYS:
            continue  # older checkpoints kept a full copy of the model as the teacher
        new = k
        for pattern, repl in _LEGACY_RENAMES:
            new, n = re.subn(pattern, repl, new)
            if n:
                break
        else:
            raise KeyError(f'unexpected key in legacy checkpoint: {k}')
        out[new] = v
    return out


def load_state_dict(path):
    """Model state dict of a checkpoint of this package or of the earlier code (converted)."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    sd = ckpt.get('model', ckpt)
    return convert_legacy_state_dict(sd) if is_legacy(sd) else sd


def encoder_state_dict(state_dict, which='teacher'):
    """Encoder weights ('teacher' = EMA encoder, used for evaluation, or 'encoder' = student)."""
    prefix = which + '.'
    sd = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    if not sd:
        raise KeyError(f'no {which}.* weights in the state dict')
    return sd


def load_encoder(path, arch, which='teacher'):
    """Frozen ViT encoder from a pre-training checkpoint (EMA teacher by default), in eval mode."""
    sd = encoder_state_dict(load_state_dict(path), which)
    model = VisionTransformer(**ARCHS[arch])
    model.load_state_dict(sd, strict=True)
    return model.eval()


__all__ = ['convert_legacy_state_dict', 'load_state_dict', 'encoder_state_dict', 'load_encoder',
           'resize_pos_embed', 'is_legacy']
