# Copyright (c) 2026 Okinawa Institute of Science and Technology Graduate University. All rights reserved.
# PhiJEPA Non-commercial License: non-commercial use only. See the LICENSE file.
"""Position-preserving photometric corruption used by PhiJEPA (on the GPU, per image)."""

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BLUR_TAPS = 23


def _luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _gaussian_blur(x, sigma):
    """Separable Gaussian blur with a per-image sigma [N] (reflect padding), x: [N, C, H, W]."""
    n, c, h, w = x.shape
    t = torch.arange(BLUR_TAPS, device=x.device, dtype=torch.float32) - BLUR_TAPS // 2
    k = torch.exp(-t[None] ** 2 / (2 * sigma[:, None] ** 2))
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(c, 0)  # [N*C, taps]
    pad = BLUR_TAPS // 2
    y = F.pad(x.reshape(1, n * c, h, w), (pad, pad, 0, 0), mode='reflect')
    y = F.conv2d(y, k.view(n * c, 1, 1, BLUR_TAPS), groups=n * c)
    y = F.pad(y, (0, 0, pad, pad), mode='reflect')
    y = F.conv2d(y, k.view(n * c, 1, BLUR_TAPS, 1), groups=n * c)
    return y.view(n, c, h, w)


@torch.no_grad()
def photometric_corruption(imgs, p):
    """Corrupt ImageNet-normalised images [N, 3, H, W]; each image is corrupted with probability p.

    A corrupted image goes through, each step with its own probability: colour jitter (0.8; brightness and
    contrast factors U(0.6, 1.4), saturation U(0.8, 1.2)), grayscale (0.2), Gaussian blur (0.5; sigma
    U(0.1, 2) pixels), solarisation (0.2; threshold 0.5) and additive Gaussian noise (0.2; std 0.05). Pixel
    positions are unchanged. Returns the corrupted batch with the same normalisation and dtype.
    """
    n = imgs.shape[0]
    dev, dtype = imgs.device, imgs.dtype
    mean = torch.tensor(IMAGENET_MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    x = imgs.float() * std + mean

    def draw():
        return torch.rand(n, 1, 1, 1, device=dev)

    # the order of the random draws below is part of the definition (it fixes the stream for a given seed)
    corrupt = draw() < p
    jitter = corrupt & (draw() < 0.8)
    y = x * (0.6 + 0.8 * draw())  # brightness
    m = _luma(y).mean(dim=(2, 3), keepdim=True)
    y = (y - m) * (0.6 + 0.8 * draw()) + m  # contrast
    g = _luma(y)
    y = (y - g) * (0.8 + 0.4 * draw()) + g  # saturation
    x = torch.where(jitter, y.clamp(0, 1), x)
    x = torch.where(corrupt & (draw() < 0.2), _luma(x).expand(-1, 3, -1, -1), x)  # grayscale
    sigma = 0.1 + 1.9 * torch.rand(n, device=dev)
    x = torch.where(corrupt & (draw() < 0.5), _gaussian_blur(x, sigma), x)
    x = torch.where(corrupt & (draw() < 0.2), torch.where(x >= 0.5, 1 - x, x), x)  # solarise
    noisy = corrupt & (draw() < 0.2)
    x = torch.where(noisy, (x + 0.05 * torch.randn_like(x)).clamp(0, 1), x)
    return ((x - mean) / std).to(dtype)
