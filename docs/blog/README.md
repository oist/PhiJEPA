# Imagining what you cannot see: PhiJEPA, a hippocampus-inspired way to learn robust visual representations

*December 2026 · Makoto Yamada (OIST), Ayoub Rhim, Yao-Hung Hubert Tsai*

**Paper:** [arXiv:2611.27516](https://arxiv.org/abs/2611.27516) · **Code:** [github.com/oist/PhiJEPA](https://github.com/oist/PhiJEPA) · **Weights:** [Hugging Face](https://huggingface.co/OIST-MLDS-Unit/phijepa-vith16)

---

## We see more than what is in front of our eyes

When a hand covers half of a coffee cup, you still know it is a cup. When a car appears blurry in the fog, you still know it is a car. People constantly fill in what they cannot see from what they can.

Can an AI system learn to do the same, without anyone telling it what objects are?

In our new paper we introduce **PhiJEPA**, a self-supervised method that learns to infer the *content* of hidden image regions, even when the visible part of the image is noisy, blurred or discoloured. We also find that this ability is directly useful for robot planning when the scene is partially hidden.

---

## Learning from images alone

Most of the progress in computer vision once relied on labels: millions of images annotated by people as "dog", "car" or "chair". **Self-supervised learning** removes that need: the model learns from the images themselves.

One influential idea is the **joint-embedding predictive architecture (JEPA)**, and its image version I-JEPA. Part of an image is hidden, and the model must predict the hidden part from the visible part. Importantly, it does not redraw the missing pixels. It predicts an abstract *representation* of the hidden region: not every texture detail of the cup, but the fact that the rest of a cup is there.

PhiJEPA builds on this idea.

---

## Inspiration from the hippocampus

The hippocampus, a brain region essential for memory, is thought to predict the future from past information. Two of its subregions, **CA3** and **CA1**, form a two-step pathway. In earlier work we proposed PhiNet, a learning method inspired by this pathway. PhiJEPA brings the same principle to hidden-region prediction:

1. **Stage 1 (CA3).** From the visible patches, the model predicts the hidden region. Its target, however, is computed from a *differently corrupted* copy of the image (for example with altered colours or blur).
2. **Stage 2 (CA1).** A small network turns that prediction into the representation of the *clean* image.

In short: first imagine the hidden content roughly, with the noise; then clean it up. Because the visible input is also randomly corrupted during training, the model learns to ignore nuisance changes in appearance and to focus on what is actually there.

![PhiJEPA overview](figures/method.png)

*The two-stage prediction. The student sees only a sparse, corrupted part of the image. The predictor (CA3) predicts the teacher's features of the hidden patches under an independent corruption, and a small token-wise network (CA1) maps them to the features of the clean image.*

---

## What the model learns

**Better understanding of hidden regions.** When the model sees only a quarter of the image, the features it predicts for the hidden patches identify the objects there more accurately than those of a model trained without the two stages.

![Predicting a hidden region](figures/hidden_region.png)

*Both models see the same 25% of the patches. Their predictions for the outlined hidden patches are turned into a segmentation map; the number is the fraction of hidden pixels labelled correctly.*

![Webcam demo](figures/demo.gif)

*Webcam demo with the ViT-L/16 model. Left: input with 75% of the patches hidden. Right: the features PhiJEPA predicts for the hidden patches, passed through a small classifier that colours the "person" region. PhiJEPA itself is pre-trained without any labels; only this classifier is trained separately, with PhiJEPA frozen, on PASCAL VOC images and their object masks (including people). Even as the pose changes, the person's shape is filled in from a few visible patches.*

**Better dense features at a practical cost.** On semantic segmentation with frozen features, PhiJEPA outperforms I-JEPA and the recent DSeq-JEPA at the ViT-B/16 scale, while needing less training compute than I-JEPA.

**Robustness to corrupted images.** Its features remain useful under blur, noise and colour changes, where a model trained without the corruption and the second stage degrades much more.

![Webcam demo with input noise](figures/demo_noise.gif)

*The same demo with strong noise added to the input. Even when the visible patches are corrupted, the person's shape is still filled in.*

**Scaling.** The same objective works for larger models (ViT-L/16 and ViT-H/16). The ViT-H/16 model gives the highest VOC segmentation accuracy among the ViT-L and ViT-H checkpoints we evaluated, although iBOT ViT-L/16 remains ahead on ADE20K and on ImageNet classification with an attentive probe.

![Scaling to ViT-L and ViT-H](figures/scaling.png)

*Larger models. Horizontal axis: pre-training compute; vertical axes, from left: segmentation accuracy on PASCAL VOC and ADE20K, ImageNet classification with an attentive probe, and VOC accuracy on noisy images. Filled stars: PhiJEPA (ViT-L and ViT-H); open markers: public checkpoints of other methods. DSeq-JEPA is drawn as a dashed line because its training compute is not reported.*

---

## Using the model's imagination to plan

The part we find most exciting concerns robots.

A robot that manipulates objects often relies on a **world model**: a model that predicts how the scene will change if the robot takes certain actions, so that it can plan ahead. But real scenes are messy. The object to move may be hidden behind something, and the camera image may be blurred. If the robot cannot see the object, it cannot plan well.

We took the predictor that PhiJEPA learned during pre-training and used it, **as is, without any further training**, to fill in the hidden part of the camera image before planning. We plugged the frozen encoder into a world model (DINO-WM) and tested two simulated tasks: pushing a T-shaped block to a goal (PushT) and moving a cube with a robot arm (OGBench-Cube).

![Planning success under occlusion and blur](figures/planning.png)

*Planning success with frozen encoders. Hatched bars: PhiJEPA without completion; dark blue: PhiJEPA with the occluded patches completed by its own predictor.*

On PushT, completing the hidden patches with the predictor roughly **doubles** PhiJEPA's success when the block is occluded, and the gain is largest when the image is also blurred. On the cube task, completion also gives the highest success among the encoders shown under occlusion, but the gain is smaller.

---

## Limitations

- The robot experiments are in **simulation**, with a synthetic occluder at a known location. Natural occluders, real robots and genuinely ambiguous scenes remain open.
- When the visible context cannot determine what is hidden, the predictor may produce plausible but incorrect content.
- On tasks where fine colour or texture differences matter, methods trained to be invariant to augmented views can be more accurate.

---

## Closing thoughts

Filling in what we cannot see is so natural for us that we rarely notice it. PhiJEPA is one step toward giving machines this ability, using a principle borrowed from the brain. The same "imagination" learned during self-supervised pre-training turns out to help a robot plan when its view is partially hidden. Next, we would like to take this to real environments and real robots.

---

## Links

- Paper: [PhiJEPA: Robust Visual Representations for World Models via Denoising Latent Predictions](https://arxiv.org/abs/2611.27516)
- Code: [github.com/oist/PhiJEPA](https://github.com/oist/PhiJEPA)
- Pre-trained weights: [ViT-B/16](https://huggingface.co/OIST-MLDS-Unit/phijepa-vitb16), [ViT-L/16](https://huggingface.co/OIST-MLDS-Unit/phijepa-vitl16), [ViT-H/16](https://huggingface.co/OIST-MLDS-Unit/phijepa-vith16)

```bibtex
@article{yamada2026phijepa,
  title   = {{PhiJEPA}: Robust Visual Representations for World Models via Denoising Latent Predictions},
  author  = {Yamada, Makoto and Rhim, Ayoub and Tsai, Yao-Hung Hubert},
  journal = {arXiv preprint arXiv:2611.27516},
  year    = {2026}
}
```
