# Copyright (c) 2026 Okinawa Institute of Science and Technology Graduate University. All rights reserved.
# PhiJEPA Non-commercial License: non-commercial use only. See the LICENSE file.
"""Pre-training of PhiJEPA / Simple I-JEPA on ImageNet-1K.

    torchrun --nproc_per_node=4 -m phijepa.train --data_path /path/to/imagenet --output_dir runs/phijepa_b16

The data folder must contain ``train/<wnid>/*.JPEG``. See README.md for the recipes of the paper.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torchvision.datasets as datasets
import torchvision.transforms as T

from .corruption import IMAGENET_MEAN, IMAGENET_STD
from .model import PhiJEPA


def get_args(argv=None):
    p = argparse.ArgumentParser('PhiJEPA pre-training')
    # model
    p.add_argument('--arch', default='vit_base_patch16')
    p.add_argument('--pred_depth', type=int, default=1, help='predictor blocks (ViT-B: 1, ViT-L/H: 4)')
    p.add_argument('--context_ratio', type=float, default=0.25, help='fraction of patches in the context')
    p.add_argument('--corrupt_p', type=float, default=1.0, help='probability that a view is corrupted (0: off)')
    p.add_argument('--ca3_target', default='indep', choices=['indep', 'same', 'clean'])
    p.add_argument('--no_ca1', dest='ca1', action='store_false', help='no CA1 head (Simple I-JEPA: also '
                   '--corrupt_p 0)')
    p.add_argument('--ca1_weight', type=float, default=0.5)
    p.add_argument('--ca1_positions', default='target', choices=['target', 'context'])
    # optimisation
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--warmup_epochs', type=int, default=40)
    p.add_argument('--batch_size', type=int, default=512, help='per GPU')
    p.add_argument('--accum_iter', type=int, default=4, help='gradient accumulation steps')
    p.add_argument('--blr', type=float, default=1.5e-4, help='lr = blr * effective batch size / 256')
    p.add_argument('--lr', type=float, default=None, help='absolute lr (overrides --blr)')
    p.add_argument('--min_lr', type=float, default=0.0)
    p.add_argument('--weight_decay', type=float, default=0.1)
    p.add_argument('--clip_grad', type=float, default=3.0)
    p.add_argument('--ema', type=float, nargs=3, default=(0.99, 0.999, 0.9999),
                   help='teacher momentum in the first half, third quarter and last quarter of the updates')
    p.add_argument('--precision', default='bf16', choices=['bf16', 'fp32'],
                   help='bf16: bf16 autocast for the encoders (the predictor runs in fp32)')
    p.add_argument('--grad_checkpointing', action='store_true')
    # data and bookkeeping
    p.add_argument('--data_path', required=True)
    p.add_argument('--input_size', type=int, default=224)
    p.add_argument('--num_workers', type=int, default=10)
    p.add_argument('--output_dir', default='')
    p.add_argument('--save_every', type=int, default=10)
    p.add_argument('--resume', default='')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--print_freq', type=int, default=20)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------- schedules

def learning_rate(epoch_float, args):
    """Linear warm-up to args.lr, then half-cycle cosine to args.min_lr (epoch_float may be fractional)."""
    if epoch_float < args.warmup_epochs:
        return args.lr * epoch_float / args.warmup_epochs
    progress = (epoch_float - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def teacher_momentum(update, total_updates, ema):
    """Step schedule: ema[0] for the first half of the updates, ema[1] for the third quarter, ema[2] after."""
    if update < 0.5 * total_updates:
        return ema[0]
    if update < 0.75 * total_updates:
        return ema[1]
    return ema[2]


def param_groups(model, weight_decay):
    """Weight decay on all trainable weights except biases and 1-D parameters (norm scales)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith('.bias') else decay).append(p)
    return [{'params': no_decay, 'weight_decay': 0.0}, {'params': decay, 'weight_decay': weight_decay}]


# ---------------------------------------------------------------------------------------------- training

def train_one_epoch(model, ddp_model, loader, optimizer, scaler, epoch, args, log=print):
    """One epoch. ``model`` is the bare PhiJEPA module, ``ddp_model`` the (possibly) DDP-wrapped one."""
    ddp_model.train()
    steps = len(loader)
    updates_per_epoch = (steps + args.accum_iter - 1) // args.accum_iter
    total_updates = updates_per_epoch * args.epochs
    update = epoch * updates_per_epoch
    use_bf16 = args.precision == 'bf16'
    device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
    sums, count, t0 = {}, 0, time.time()
    optimizer.zero_grad()
    for step, (imgs, _) in enumerate(loader):
        if step % args.accum_iter == 0:
            lr = learning_rate(epoch + step / steps, args)
            for g in optimizer.param_groups:
                g['lr'] = lr
        imgs = imgs.to(args.device, non_blocking=True)
        is_update = (step + 1) % args.accum_iter == 0 or step + 1 == steps
        sync = ddp_model.no_sync() if (hasattr(ddp_model, 'no_sync') and not is_update) else _null()
        with sync:
            with torch.autocast(device_type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = ddp_model(imgs)
            values = torch.stack([loss.detach()] + [v.float() for v in model.logs.values()]).float().tolist()
            if not math.isfinite(values[0]):
                sys.exit(f'loss is {values[0]}, stopping')
            scaler.scale(loss / args.accum_iter).backward()
        if is_update:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            model.update_teacher(teacher_momentum(update, total_updates, args.ema))
            update += 1
        names = ['loss'] + list(model.logs)
        for k, v in zip(names, values):
            sums[k] = sums.get(k, 0.0) + v
        count += 1
        if step % args.print_freq == 0:
            log(f'epoch {epoch} [{step}/{steps}] lr {optimizer.param_groups[0]["lr"]:.3e} '
                + ' '.join(f'{k} {v:.4f}' for k, v in zip(names, values)) + f' ({time.time() - t0:.0f}s)')
    return {k: v / max(count, 1) for k, v in sums.items()}


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def setup_distributed(args):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank, args.world_size = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(args.gpu)
        dist.init_process_group('nccl', init_method='env://', world_size=args.world_size, rank=args.rank)
        dist.barrier()
        args.distributed = True
    else:
        args.rank, args.world_size, args.gpu, args.distributed = 0, 1, 0, False
    args.device = torch.device('cuda', args.gpu) if torch.cuda.is_available() else torch.device('cpu')


def save_checkpoint(path, model, optimizer, scaler, epoch, args):
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                'epoch': epoch, 'args': vars(args)}, path)


def main(args):
    setup_distributed(args)
    is_main = args.rank == 0
    torch.manual_seed(args.seed + args.rank)
    np.random.seed(args.seed + args.rank)
    torch.backends.cudnn.benchmark = True
    if args.precision == 'bf16':  # TF32 for what stays in fp32 (predictor, losses)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    transform = T.Compose([
        T.RandomResizedCrop(args.input_size, scale=(0.2, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    dataset = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform)
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=args.world_size, rank=args.rank,
                                                  shuffle=True)
    loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=args.batch_size,
                                         num_workers=args.num_workers, pin_memory=True, drop_last=True)

    model = PhiJEPA(arch=args.arch, img_size=args.input_size, pred_depth=args.pred_depth,
                    context_ratio=args.context_ratio, corrupt_p=args.corrupt_p, ca3_target=args.ca3_target,
                    ca1=args.ca1, ca1_weight=args.ca1_weight, ca1_positions=args.ca1_positions)
    model.grad_checkpointing = args.grad_checkpointing
    model.to(args.device)
    eff_batch = args.batch_size * args.accum_iter * args.world_size
    if args.lr is None:
        args.lr = args.blr * eff_batch / 256
    ddp_model = model
    if args.distributed:
        ddp_model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
    optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = ckpt['epoch'] + 1
    if is_main:
        print(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
        print(f'effective batch {eff_batch}, lr {args.lr:.3e}, {len(dataset)} images')
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        stats = train_one_epoch(model, ddp_model, loader, optimizer, scaler, epoch, args,
                                log=print if is_main else (lambda *a: None))
        if is_main and args.output_dir:
            if epoch % args.save_every == 0 or epoch + 1 == args.epochs:
                save_checkpoint(os.path.join(args.output_dir, f'checkpoint-{epoch}.pth'), model, optimizer,
                                scaler, epoch, args)
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps({'epoch': epoch, **stats}) + '\n')
    if args.distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main(get_args())
