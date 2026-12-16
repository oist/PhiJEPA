# Verification against the earlier research code

This repository is a clean rewrite of the research code that produced our PhiJEPA results. We compared the
two on CPU, in fp32, using PyTorch 2.5.1 on one node (240 cores).

## Model: same weights and seed give the same loss and gradients

We copied the old model's weights into the new one through `phijepa.checkpoint.convert_legacy_state_dict`,
then ran one training forward and backward pass on the same input with the same seed.

Setup: ViT-B/16, batch 4.

| Configuration | Loss (old = new) | Max gradient difference |
|---|---|---|
| PhiJEPA, p = 1, 1 predictor block | 2.84606743 | 1.9e-9 |
| PhiJEPA, p = 1, 4 predictor blocks | 2.89808393 | 1.9e-9 |
| PhiJEPA, p = 0.5 | 2.81729841 | 1.9e-9 |
| Simple I-JEPA (p = 0, no CA1) | 1.76848602 | 9.3e-10 |
| CA3 target = clean image, no CA1 | 1.76882732 | 9.3e-10 |
| CA3 target = student's corrupted image | 2.80549526 | 1.9e-9 |
| CA1 at the context positions | 2.84412646 | 1.9e-9 |

- The losses are bit-identical. Every trainable parameter receives a gradient.
- The photometric corruption is bit-identical, and it leaves the random-number generator in the same
  state.
- The gradient differences come from a different order of floating-point operations in the backward pass.

## Training loop

The run had 12 steps over 2 epochs, with:

- gradient accumulation 2;
- gradient clipping 0.5;
- warm-up and cosine learning-rate schedule;
- the three-step teacher-momentum schedule.

Setup: ViT-S/16, 2 predictor blocks, PhiJEPA with p = 1.

The old training loop accumulates gradients only under DistributedDataParallel, which is how all our runs
were trained. The test therefore gives the old model a `no_sync` context.

| Optimiser | Max loss difference over the 12 steps | Student weights | Teacher weights |
|---|---|---|---|
| SGD (momentum 0.9) | 1.2e-7 | 6.4e-9 | 1.2e-8 |
| AdamW (0.9, 0.95), as in pre-training | 1.2e-7 | 1.1e-6 | 9.1e-7 |

The weight columns give ||old − new|| / ||change from initialisation||.

The two codes put the same parameters into the weight-decay and no-decay groups.

## Existing checkpoints

We took the EMA teacher encoders of the final (epoch 399) checkpoints of our ViT-B/16 (p = 1) and
ViT-L/16 (4 predictor blocks) runs. We compared features at 448 px, the evaluation resolution, from the
old evaluation loader and from `phijepa.load_encoder(...).features`:

- **Last block:** max difference 0 for both models.
- **Block 8:** max difference 0 for both models.

At 224 px the two differ by up to 2e-2 (ViT-B). This is an artefact of the old test path, not a
difference in the encoders: the old loader stored a position embedding already resized to 448 px and
resized it back to 224 px. The new code uses the original 224-px embedding.

## Linear segmentation on PASCAL VOC 2012

These are VOC val mIoU values from `eval/linear_seg.py` (new code), compared with the results the earlier
evaluation code obtained for the same checkpoints:

| Checkpoint | lr 1e-3 | lr 3e-3 | lr 1e-2 | Earlier code |
|---|---|---|---|---|
| PhiJEPA ViT-B/16, p = 1, epoch 399 | 69.30 | 69.33 | 68.83 | 69.30 / 69.33 / 68.83 |
| PhiJEPA ViT-L/16, 4 predictor blocks, epoch 399 | 74.67 | 74.15 | 73.62 | 74.67 / 74.15 / 73.62 |

## Not verified

- **GPU and multi-GPU runs:** the bf16 GPU path and multi-GPU DDP training have not been run with this
  code yet. They use the same autocast regions as the old code: the encoders in bf16, the predictor blocks
  in fp32.
- **Initial weights:** for the same seed, a new run starts from different initial weights than the old
  code, because the old model also initialised modules that PhiJEPA does not use. The initial weights have
  the same distribution.
