# Code walkthrough

This file explains every part of the project, in the order the data flows through it.
Read it once with the code open beside it.

```
xpc/data.py          load PneumoniaMNIST, normalise, balance classes
xpc/model.py         ResNet-18 adapted to 64x64 grayscale
train.py             training loop, model selection on validation AUC
xpc/metrics.py       AUC, sensitivity, specificity, balanced accuracy
xpc/explain.py       Grad-CAM, Integrated Gradients, random control (Captum)
xpc/faithfulness.py  deletion curve and its AUC
evaluate_xai.py      runs the comparison, bootstrap CIs, figures
export_space.py      ONNX export, Grad-CAM check, pre-computed IG for the demo
space/index.html     browser demo for Hugging Face Spaces (static)
tests/test_smoke.py  checks that run without the dataset
```

## 1. Data (`xpc/data.py`)

**PneumoniaMNIST** is part of MedMNIST v2 (Yang et al., *Scientific Data* 2023). It is a
downsampled version of the pediatric chest X-ray set of Kermany et al. (*Cell* 2018).
Splits: 4,708 train, 524 validation, 624 test. Labels: 0 normal, 1 pneumonia.
We use the 64 px version from MedMNIST+.

- **Normalisation to [-1, 1]** (`mean = std = 0.5`). This makes the value `-1` mean
  "black". `BLACK` is used later as the Integrated Gradients baseline and as the value
  that "deleted" pixels get. Keeping one definition in one place stops subtle bugs.
- **Class imbalance.** The training set is roughly 1 normal : 2.9 pneumonia. A model that
  always says "pneumonia" gets about 74% training accuracy. `WeightedRandomSampler` draws
  each image with probability proportional to `1 / count(its class)`, so batches are
  about 50/50. The alternative is a weighted loss; both are fine, oversampling is simpler
  to explain.
- **Augmentation is mild and has no flips.** Chest X-rays have a fixed orientation
  (the heart sits on one side). A horizontal flip creates anatomically wrong images.

## 2. Model (`xpc/model.py`)

Standard torchvision ResNet-18, trained from scratch, with two changes:

1. `conv1` takes 1 input channel instead of 3.
2. For small images the stem is a 3x3 stride-1 conv with no max-pool. The ImageNet stem
   (7x7 stride 2, then max-pool) shrinks a 64 px image to 16 px immediately, so `layer4`
   would be 2x2. Grad-CAM works on `layer4`, and a 2x2 map is almost useless. With the
   small stem, `layer4` is 8x8.

## 3. Training (`train.py`, `xpc/metrics.py`)

AdamW, cosine learning-rate schedule, cross-entropy. After each epoch we compute
**validation AUC** and keep the checkpoint with the best one. We pick on AUC rather than
accuracy because AUC does not depend on the 0.5 threshold or on class balance.
The test set is used **once**, at the end.

Metrics reported:

| Metric | Meaning here |
|---|---|
| AUC | probability that a random pneumonia image scores higher than a random normal one |
| Sensitivity | % of pneumonia cases caught (missing these is the dangerous error) |
| Specificity | % of normal cases correctly cleared |
| Balanced accuracy | mean of the two, robust to imbalance |

Known quirk of this dataset: the official test split has a different class balance from
train (about 37% normal vs 26%), and models on PneumoniaMNIST commonly show lower
specificity on test than on validation.

## 4. Explanations (`xpc/explain.py`)

All methods explain the **predicted** class and return one score per pixel, shape (N, H, W).

**Grad-CAM** (Selvaraju et al., ICCV 2017).
Take the feature maps `A_k` of `layer4` (512 channels, 8x8). Compute the gradient of the
class score with respect to each map, average it over space to get a weight `α_k`, then
`ReLU(Σ_k α_k A_k)`. Upsample bilinearly to 64x64.
Strengths: smooth, class-discriminative, cheap (one backward pass).
Weakness: resolution is limited to 8x8, so it can only say "this region".

**Integrated Gradients** (Sundararajan et al., ICML 2017).
`IG_i(x) = (x_i - x'_i) · ∫₀¹ ∂f(x' + α(x - x'))/∂x_i dα`, approximated with 64 steps.
`x'` is the baseline, here an all-black image.
Strengths: pixel-level, satisfies *completeness* (attributions sum to `f(x) - f(x')`),
signed (shows evidence for and against).
Weaknesses: noisy, 64x more expensive, and the result depends on the baseline you choose.
A black baseline means black pixels can never get attribution, because `x_i - x'_i = 0`.

**Random** is a control: a random ranking of pixels. If a method does not beat random on
the faithfulness test, it is not telling you anything about the model.

## 5. Faithfulness: the deletion curve (`xpc/faithfulness.py`)

From Petsiuk et al. (RISE, BMVC 2018). An explanation is *faithful* if it ranks pixels by
how much the model actually depends on them. So:

1. Sort pixels from most to least important by the attribution map.
2. For k = 0%, 5%, ..., 100%, set the top-k pixels to black and record P(predicted class).
3. Area under that curve = **deletion AUC**. Lower means the model's confidence collapsed
   sooner, so the explanation found the important pixels.

Details in the code:

- `scatter_` writes the baseline into the top-k positions of each flattened image in one
  call, for the whole batch.
- Grad-CAM maps are upsampled from 8x8 and contain many near-equal values. A tiny random
  jitter (`1e-9 × max`) breaks those ties without changing the real order.
- The first point (0% deleted) is identical for all methods and so is the last (100%,
  an all-black image). `tests/test_smoke.py` checks the second property.

`evaluate_xai.py` also reports a 95% bootstrap confidence interval for each mean AUC and
a **paired** comparison (same images, Grad-CAM vs IG), which is the statistically correct
way to compare two methods on the same test set.

**Limitation to know:** deleting pixels creates images the model never saw in training
(black holes). Part of the confidence drop may come from that, not from removing evidence.
This is the argument behind ROAR (Hooker et al., NeurIPS 2019), which retrains the model
on deleted images. Mention it if asked "what's wrong with your metric?".

## 6. Demo (`export_space.py`, `space/index.html`)

Hugging Face now charges for Spaces that run Python, so the demo is a **static** page
and the model runs in the visitor's browser with ONNX Runtime Web.

`export_space.py` wraps the model in `LogitsAndCam`, which returns two outputs: the
logits and a Grad-CAM map for each class. A neat trick makes this possible without
gradients. After `layer4` the network only does global average pooling and one linear
layer, so `logit_c = Σ_k w_ck · mean(A_k) + b_c`. The gradient of `logit_c` with respect to
every position of feature map `A_k` is therefore the constant `w_ck / (H·W)`, Grad-CAM's
channel weight is that same constant, and Grad-CAM becomes `ReLU(Σ_k w_ck A_k)` (a
positive scale does not matter after normalising). This is the original CAM of Zhou et al.
(CVPR 2016); Grad-CAM generalises it to architectures where the shortcut does not hold.
The script checks the result against Captum before exporting.

Integrated Gradients cannot be done this way because it needs gradients at 64 points
along a path, so the script pre-computes IG overlays for the six example images.

`index.html` loads `model.onnx`, converts an image to 64x64 grayscale with the same
luminance weights as PIL, normalises it, runs the model, applies softmax, and draws the
Grad-CAM map of the predicted class with a `jet` colour map. The `space/README.md`
front-matter (`sdk: static`) is what Hugging Face reads to serve the page.

---

## Futher Experiment

Adebayo et al., "Sanity Checks for Saliency Maps" (NeurIPS 2018) showed that some popular
saliency methods produce almost the same picture even when the model's weights are
random, which means they explain the *image*, not the *model*. You test this directly:

1. Load the trained model. Compute Grad-CAM and IG maps for ~100 test images.
2. Re-initialise the weights layer by layer, from the top (`fc`, then `layer4`,
   `layer3`, ...) down to `conv1` ("cascading randomisation"). Use
   `module.reset_parameters()` on every conv, linear and batch-norm layer in that block.
3. After each step, recompute the maps and measure the **Spearman rank correlation** with
   the original maps (`scipy.stats.spearmanr` on the flattened absolute values),
   averaged over images.
4. Plot correlation vs "layers randomised" for both methods.

A good method's correlation should fall quickly towards 0. If one stays high, that is a
finding. It takes about 60 to 80 lines in a new file `sanity_check.py`, reuses
`xpc.explain`, and runs in a few minutes on CPU.
