# PhiJEPA

PhiJEPA is a self-supervised method for learning visual representations. It extends the two-stage
prediction of PhiNet to masked latent prediction in a joint-embedding predictive architecture (JEPA).
It is built on **Simple I-JEPA**: a single-encoder JEPA with a sparse random context, one square target
block plus scattered targets, and a light predictor. PhiJEPA adds two things to it:

- **Corrupted views.** The student encodes the context of the image under a random photometric
  corruption *a1*. The corruption is applied with probability *p*; it consists of colour jitter,
  grayscale, blur, solarisation and noise, and leaves pixel positions unchanged.
- **Two prediction stages.**
  - **CA3** (the predictor) predicts, at the target positions, the EMA teacher's tokens of the same image
    under an *independent* corruption *a2*.
  - **CA1** (a token-wise two-layer MLP) maps each CA3 prediction to the teacher's tokens of the
    *clean* image.

Loss = CA3 cosine loss + λ · CA1 cosine loss on the target positions (λ = 0.5).

Paper: [PhiJEPA: Robust Visual Representations for World Models via Denoising Latent Predictions](https://arxiv.org/abs/2611.27516)
(arXiv:2611.27516).

The paper also shows that the pre-trained predictor can complete the occluded patch tokens of a frozen-encoder world model (DINO-WM) at planning time, on PushT and OGBench-Cube; the world-model experiments are not part of this repository.

A non-technical overview is in the [blog post](docs/blog/README.md).

Pre-trained weights (ViT-B/16, ViT-L/16, ViT-H/16) are on Hugging Face; see [Pre-trained models](#pre-trained-models).
This code is a rewrite of the research code used for the paper; re-training with it may give slightly different results.

## Installation

```bash
pip install torch torchvision numpy pillow
```

The code was used with Python 3.9, PyTorch 2.5 and torchvision 0.20. There are no other dependencies; the
Vision Transformer is implemented in `phijepa/vit.py`.

## Pre-training on ImageNet-1K

`--data_path` must contain `train/<class>/*.JPEG`. The effective batch size is
`batch_size × accum_iter × number of GPUs`, and `lr = blr × effective batch / 256`.
The recipes below use one node with 4 GPUs, for an effective batch of 8192.

**ViT-B/16** (1 predictor block, p = 1):

```bash
torchrun --nproc_per_node=4 -m phijepa.train --data_path /path/to/imagenet --output_dir runs/phijepa_b16 \
  --arch vit_base_patch16 --pred_depth 1 --batch_size 512 --accum_iter 4 \
  --blr 1.5e-4 --clip_grad 3.0 --ema 0.99 0.999 0.9999 \
  --corrupt_p 1.0 --ca3_target indep --ca1_weight 0.5
```

**ViT-L/16** (4 predictor blocks):

```bash
torchrun --nproc_per_node=4 -m phijepa.train --data_path /path/to/imagenet --output_dir runs/phijepa_l16 \
  --arch vit_large_patch16 --pred_depth 4 --batch_size 256 --accum_iter 8 \
  --blr 7.5e-5 --clip_grad 1.0 --ema 0.996 0.999 0.9999
```

**ViT-H/16** (4 predictor blocks; the recipe of the released ViT-H/16 weights):

```bash
torchrun --nproc_per_node=4 -m phijepa.train --data_path /path/to/imagenet --output_dir runs/phijepa_h16 \
  --arch vit_huge_patch16 --pred_depth 4 --batch_size 128 --accum_iter 16 \
  --blr 3.75e-5 --clip_grad 1.0 --ema 0.999 0.9995 0.9999
```

**Defaults shared by all recipes:**

| Setting | Value |
|---|---|
| Schedule | 400 epochs, 40 of them warm-up, then cosine decay to 0 |
| Optimiser | AdamW (0.9, 0.95), weight decay 0.1 (not on biases and norm parameters) |
| Precision | bf16 autocast for the encoders; the predictor runs in fp32 |
| Context | 25% of the patches |
| Input | 224 px; `RandomResizedCrop(0.2, 1)` + horizontal flip |

The teacher momentum follows the three `--ema` values: the first for the first half of the updates, the
second for the third quarter and the third for the last quarter. `--grad_checkpointing` saves memory for
the larger models, and `--resume checkpoint-N.pth` continues a run.

**Baselines and ablations:**

- **Simple I-JEPA:** `--corrupt_p 0 --no_ca1`.
- **No CA1 stage:** `--no_ca1`.
- **CA3 target:** `--ca3_target same` uses the student's own corrupted image; `--ca3_target clean` uses the
  clean image.
- **CA1 positions:** `--ca1_positions context` applies CA1 at the visible positions instead of the targets.

Checkpoints (`checkpoint-<epoch>.pth`) contain:

- the student encoder (`encoder.*`);
- the EMA teacher encoder (`teacher.*`), which is the encoder used for evaluation;
- the predictor (`predictor.*`) and the CA1 head (`ca1.*`);
- the optimiser state.

## Evaluation: linear segmentation

Linear segmentation on PASCAL VOC 2012 (or ADE20K, `--dataset ade20k`) uses the frozen teacher's patch
tokens at 448 px. A BatchNorm + linear head is trained for 30 epochs, and the script reports val mIoU for
learning rates 1e-3, 3e-3 and 1e-2. It runs on CPU.

```bash
python eval/linear_seg.py --ckpt runs/phijepa_b16/checkpoint-399.pth --arch vit_base_patch16 \
  --voc /path/to/VOCdevkit/VOC2012 --out voc.json
```

`--block k` evaluates the tokens of block *k* (1-based), passed through the final LayerNorm.

## Pre-trained models

The weights of the models reported in the paper (epoch 399, ImageNet-1K) are on Hugging Face:

> **Note.** This repository is a rewrite of the research code used for the paper. The released weights were trained with the original research code and converted to this package's format; with the evaluation code here they reproduce the paper's results (e.g., ViT-H/16 VOC mIoU 75.9). Pre-training from scratch with this repository gives similar but not identical results (see [Verification](#verification-against-the-earlier-research-code)).

| Model | Predictor blocks | VOC mIoU | ADE20K mIoU | ImageNet attentive (%) | Weights |
|---|---|---|---|---|---|
| PhiJEPA ViT-B/16 | 1 | 69.3 | 30.7 | 75.6 | [OIST-MLDS-Unit/phijepa-vitb16](https://huggingface.co/OIST-MLDS-Unit/phijepa-vitb16) |
| PhiJEPA ViT-L/16 | 4 | 74.7 | 35.4 | 79.1 | [OIST-MLDS-Unit/phijepa-vitl16](https://huggingface.co/OIST-MLDS-Unit/phijepa-vitl16) |
| PhiJEPA ViT-H/16 | 4 | 75.9 | 36.7 | 80.5 | [OIST-MLDS-Unit/phijepa-vith16](https://huggingface.co/OIST-MLDS-Unit/phijepa-vith16) |
| I-JEPA ViT-B/16 (re-trained with the official code, 600 ep.) | -- | 61.4 | 25.4 | 73.7 | -- |
| DSeq-JEPA ViT-B/16 (public checkpoint, 600 ep.) | -- | 63.8 | 28.3 | 75.8 | -- |
| I-JEPA ViT-H/14 (public checkpoint, 300 ep.) | -- | 68.5 | 30.9 | 80.3 | -- |
| DSeq-JEPA ViT-H/14 (public checkpoint) | -- | 68.9 | 32.5 | 80.6 | -- |

Frozen features of the last block. VOC and ADE20K: linear segmentation at 448 px (val mIoU); ImageNet:
attentive probe (top-1). I-JEPA and DSeq-JEPA are shown for reference: last block, evaluated with the same protocols in the paper. I-JEPA ViT-B/16 was re-trained with the official I-JEPA code and the recipe of DSeq-JEPA; the others are public ImageNet-1K checkpoints. The ViT-H/14 models use 14-pixel patches. Each repository has two files:

- `phijepa-<model>-encoder.pth`: the EMA teacher encoder, used for all evaluations, with the common ViT
  parameter names;
- `phijepa-<model>.pth`: the full model in this package's format (student encoder, EMA teacher, predictor
  and CA1 head; no optimiser state).

```python
import torch
from huggingface_hub import hf_hub_download
from phijepa import load_encoder
from phijepa.vit import VisionTransformer, ARCHS

# encoder only
path = hf_hub_download('OIST-MLDS-Unit/phijepa-vitb16', 'phijepa-vitb16-encoder.pth')
encoder = VisionTransformer(**ARCHS['vit_base_patch16'])
encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
encoder.eval()

# or the EMA teacher of the full model
path = hf_hub_download('OIST-MLDS-Unit/phijepa-vitb16', 'phijepa-vitb16.pth')
encoder = load_encoder(path, 'vit_base_patch16')
```

## Using the encoder

```python
from phijepa import load_encoder
encoder = load_encoder('checkpoint-399.pth', 'vit_base_patch16')  # EMA teacher, eval mode
feats = encoder.features(images)  # [B, (H/16)(W/16), D] patch tokens; any input size
```

`tools/convert_checkpoint.py ckpt.pth encoder.pth --encoder_only` exports the encoder alone. The exported
weights use the common ViT parameter names (`patch_embed.proj`, `cls_token`, `pos_embed`, `blocks.*`,
`norm`). The same script converts checkpoints of the earlier research code (the internal "SiamJEPA" code
base) to this package's format; `load_encoder` also reads them directly.

## Verification against the earlier research code

This repository is a rewrite of the research code that produced our results. We checked on CPU, in fp32,
that it computes the same thing:

- **Corruption:** the photometric corruption is identical, including the order of the random draws.
- **Loss and gradients:** with the same weights, inputs and random seed, the old and new code give the same
  loss and gradients. We checked PhiJEPA (p = 1 and p = 0.5, 1 and 4 predictor blocks), Simple I-JEPA and
  the CA3-target and CA1-position ablations.
- **Training:** several optimiser steps, with gradient accumulation, clipping, the learning-rate schedule
  and the teacher-momentum schedule, give the same student and teacher weights.
- **Checkpoints:** existing checkpoints give the same features (ViT-B/16 and ViT-L/16, at 224 and 448 px).
- **Linear segmentation:** VOC results of existing checkpoints match the earlier evaluation code.

- **Pre-training from scratch:** VOC mIoU at epoch 399 is ViT-B/16 70.09 (earlier code: 69.33) and
  ViT-L/16 74.39 (earlier code: 74.67).

Re-running pre-training does not reproduce the numbers exactly. The initial weights differ from those of
the earlier code even with the same seed, bf16 training on GPUs is not bit-wise deterministic, and results
depend on the hardware and software environment. Expect differences of a few tenths of a point between
runs. The results are summarised in [VERIFICATION.md](VERIFICATION.md).

## Citation

```bibtex
@article{yamada2026phijepa,
  title   = {{PhiJEPA}: Robust Visual Representations for World Models via Denoising Latent Predictions},
  author  = {Yamada, Makoto and Rhim, Ayoub and Tsai, Yao-Hung Hubert},
  journal = {arXiv preprint arXiv:2611.27516},
  year    = {2026}
}
```

## License

PhiJEPA Non-commercial License, Copyright (c) 2026 Okinawa Institute of Science and Technology Graduate
University (OIST). All rights reserved. The code may be used, modified and redistributed for non-commercial
purposes only, under the conditions in [LICENSE](LICENSE). For commercial use rights, contact OIST
Innovation at tls@oist.jp.
