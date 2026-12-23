# Copyright (c) 2026 Okinawa Institute of Science and Technology Graduate University. All rights reserved.
# PhiJEPA Non-commercial License: non-commercial use only. See the LICENSE file.
"""Convert a checkpoint, or export its encoder.

    # checkpoint of the earlier research code -> this package (model weights only)
    python tools/convert_checkpoint.py old.pth new.pth
    # EMA teacher encoder only, in the common ViT layout (patch_embed.*, cls_token, pos_embed, blocks.*, norm.*)
    python tools/convert_checkpoint.py checkpoint-399.pth encoder.pth --encoder_only
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phijepa.checkpoint import encoder_state_dict, load_state_dict  # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument('--encoder_only', action='store_true')
    p.add_argument('--which', default='teacher', choices=['teacher', 'encoder'])
    a = p.parse_args()
    sd = load_state_dict(a.src)
    if a.encoder_only:
        sd = encoder_state_dict(sd, a.which)
    torch.save({'model': sd}, a.dst)
    print(f'wrote {a.dst} ({len(sd)} tensors)')
