# Copyright (c) 2026 Okinawa Institute of Science and Technology Graduate University. All rights reserved.
# PhiJEPA Non-commercial License: non-commercial use only. See the LICENSE file.
"""Linear semantic segmentation with frozen patch features (PASCAL VOC 2012 or ADE20K).

Protocol: images resized to 448 x 448 (bicubic); the frozen encoder's patch tokens after the final LayerNorm
(a 28 x 28 grid) are extracted once; a BatchNorm + linear head is trained on them for 30 epochs (AdamW, weight
decay 1e-4, batch 16, cosine schedule), its logits upsampled bilinearly to a 112 x 112 label grid for the loss
and to 448 x 448 for evaluation. Reported: val mIoU (void ignored) for each learning rate in --lrs.

    python -m eval.linear_seg --ckpt runs/phijepa_b16/checkpoint-399.pth --arch vit_base_patch16 \
        --voc /path/to/VOCdevkit/VOC2012 --out voc.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phijepa.checkpoint import load_encoder  # noqa: E402
from phijepa.corruption import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402


def get_args(argv=None):
    p = argparse.ArgumentParser('linear segmentation')
    p.add_argument('--ckpt', required=True, help='pre-training checkpoint (the EMA teacher encoder is used)')
    p.add_argument('--arch', default='vit_base_patch16')
    p.add_argument('--which', default='teacher', choices=['teacher', 'encoder'])
    p.add_argument('--block', type=int, default=0, help='features of this block (1-based), 0: last block')
    p.add_argument('--dataset', default='voc12', choices=['voc12', 'ade20k'])
    p.add_argument('--voc', default='data/VOCdevkit/VOC2012')
    p.add_argument('--ade', default='data/ADEChallengeData2016')
    p.add_argument('--img_size', type=int, default=448)
    p.add_argument('--train_label_size', type=int, default=112)
    p.add_argument('--eval_label_size', type=int, default=448)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--feat_batch', type=int, default=32)
    p.add_argument('--lrs', default='1e-3,3e-3,1e-2')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='use only the first N images of each split (testing)')
    p.add_argument('--out', default='linear_seg.json')
    return p.parse_args(argv)


def list_split(args, split):
    """-> image paths, label paths, number of classes, label offset."""
    if args.dataset == 'ade20k':
        sub = {'train': 'training', 'val': 'validation'}[split]
        ids = sorted(f[:-4] for f in os.listdir(os.path.join(args.ade, 'images', sub)) if f.endswith('.jpg'))
        ids = ids[:args.limit] if args.limit else ids
        return ([os.path.join(args.ade, 'images', sub, i + '.jpg') for i in ids],
                [os.path.join(args.ade, 'annotations', sub, i + '.png') for i in ids], 150, -1)
    ids = [l.strip() for l in open(os.path.join(args.voc, 'ImageSets/Segmentation', split + '.txt'))]
    ids = ids[:args.limit] if args.limit else ids
    return ([os.path.join(args.voc, 'JPEGImages', i + '.jpg') for i in ids],
            [os.path.join(args.voc, 'SegmentationClass', i + '.png') for i in ids], 21, 0)


def read_labels(paths, size, offset):
    """Nearest-neighbour resized label maps [N, size, size]; ignored pixels are 255 (ADE20K: class 0)."""
    out = []
    for path in paths:
        a = np.array(Image.open(path).resize((size, size), Image.NEAREST)).astype(np.int64)
        if offset:
            a = a + offset
            a[a < 0] = 255
        out.append(torch.from_numpy(a))
    return torch.stack(out)


@torch.no_grad()
def extract(encoder, paths, tf, args):
    feats = []
    for i in range(0, len(paths), args.feat_batch):
        imgs = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i + args.feat_batch]])
        feats.append(encoder.features(imgs, args.block or None).half())
    return torch.cat(feats)


class LinearHead(nn.Module):
    def __init__(self, dim, num_classes, grid):
        super().__init__()
        self.grid, self.num_classes = grid, num_classes
        self.bn = nn.BatchNorm1d(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, f, size):  # [B, L, D] -> [B, K, size, size]
        b, l, d = f.shape
        x = self.fc(self.bn(f.reshape(b * l, d).float())).reshape(b, self.grid, self.grid, self.num_classes)
        return F.interpolate(x.permute(0, 3, 1, 2), size=(size, size), mode='bilinear', align_corners=False)


def train_and_score(ftr, ytr, fva, yva, grid, num_classes, lr, args):
    torch.manual_seed(args.seed)
    head = LinearHead(ftr.shape[-1], num_classes, grid)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    steps = args.epochs * ((len(ftr) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(args.epochs):
        head.train()
        perm = torch.randperm(len(ftr))
        for i in range(0, len(ftr), args.batch):
            idx = perm[i:i + args.batch]
            loss = F.cross_entropy(head(ftr[idx], args.train_label_size), ytr[idx], ignore_index=255)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    head.eval()
    conf = torch.zeros(num_classes, num_classes, dtype=torch.long)
    with torch.no_grad():
        for i in range(0, len(fva), args.batch):
            pred = head(fva[i:i + args.batch], args.eval_label_size).argmax(1)
            y = yva[i:i + args.batch]
            v = y != 255
            conf += torch.bincount(y[v] * num_classes + pred[v], minlength=num_classes ** 2).reshape(
                num_classes, num_classes)
    tp = conf.diag().float()
    iou = tp / (conf.sum(0) + conf.sum(1) - conf.diag()).float().clamp(min=1)
    return {'miou': round(iou.mean().item() * 100, 2), 'pix_acc': round((tp.sum() / conf.sum()).item() * 100, 2),
            'per_class_iou': [round(x * 100, 1) for x in iou.tolist()]}


def main(args):
    torch.set_num_threads(os.cpu_count())
    tf = T.Compose([T.Resize((args.img_size, args.img_size), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    tr_img, tr_lab, num_classes, offset = list_split(args, 'train')
    va_img, va_lab, _, _ = list_split(args, 'val')
    ytr = read_labels(tr_lab, args.train_label_size, offset)
    yva = read_labels(va_lab, args.eval_label_size, offset)
    t0 = time.time()
    encoder = load_encoder(args.ckpt, args.arch, args.which)
    grid = args.img_size // encoder.patch_embed.patch_size
    ftr, fva = extract(encoder, tr_img, tf, args), extract(encoder, va_img, tf, args)
    del encoder
    print(f'{args.dataset}: features {tuple(ftr.shape)} / {tuple(fva.shape)} in {time.time() - t0:.0f}s', flush=True)
    res = {}
    for lr in (float(x) for x in args.lrs.split(',')):
        res[f'lr{lr:g}'] = train_and_score(ftr, ytr, fva, yva, grid, num_classes, lr, args)
        print(f'lr={lr:g}  mIoU={res[f"lr{lr:g}"]["miou"]}', flush=True)
    best = max(res, key=lambda k: res[k]['miou'])
    res['best'] = {'lr': best, 'miou': res[best]['miou']}
    print('best', json.dumps(res['best']))
    with open(args.out, 'w') as f:
        json.dump({'ckpt': args.ckpt, 'arch': args.arch, 'block': args.block, 'results': res}, f, indent=1)


if __name__ == '__main__':
    main(get_args())
