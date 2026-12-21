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

## Pre-training from scratch with this code

We pre-trained ViT-B/16 and ViT-L/16 with this code, using the same recipes as the runs reported earlier
(README). Training ran on 4 × H100 with bf16 and DistributedDataParallel, using PyTorch 2.5.1 and CUDA 12.1.

VOC linear-segmentation mIoU (best of the three learning rates; ViT-L uses lr 1e-3 at every epoch shown):

| Model | Code | Epoch 50 | 150 | 200 | 250 | 300 | 350 | 399 |
|---|---|---|---|---|---|---|---|---|
| ViT-B/16 | earlier code | 52.65 | 63.12 | 65.79 | 69.02 | 69.46 | 69.63 | **69.33** |
| ViT-B/16 | this code | 51.62 | 63.77 | 65.45 | 68.96 | 69.81 | 70.23 | **70.09** |
| ViT-L/16 | earlier code | | | | 73.29 | 74.09 | 74.57 | **74.67** |
| ViT-L/16 | this code | | | | 71.80 | 73.40 | 74.19 | **74.39** |

The learning curves agree within about one point (ViT-L at epoch 250: 1.5 points), and the gap narrows towards
the end of training. The final results differ by +0.8 (ViT-B) and −0.3 (ViT-L), in opposite directions.

## Reproducibility

Re-running pre-training does not reproduce the reported numbers exactly:

- **Initial weights.** With the same seed, this code starts from different initial weights than the earlier
  research code, because the earlier model also initialised modules that PhiJEPA does not use. The
  distribution of the initial weights is the same.
- **GPU nondeterminism.** bf16 training on GPUs is not bit-wise deterministic, so two runs with identical
  code and seed also differ.
- **Environment.** Results also depend on the hardware and software environment, such as the GPU type and
  count and the PyTorch and CUDA versions.

Expect differences of a few tenths of a VOC mIoU point between runs. This estimate is based on one run of
each code. Evaluating the existing checkpoints of the earlier code with this code reproduces the reported numbers exactly
(see above).
