# Explainable Pneumonia Classifier

**Do Grad-CAM and Integrated Gradients actually show what a chest X-ray model relies on?**
This project trains a ResNet-18 to detect pneumonia on PneumoniaMNIST, explains its
predictions with two popular attribution methods, and then *tests* those explanations
with a deletion-curve faithfulness metric against a random baseline.

[![Live demo](https://img.shields.io/badge/live%20demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/NFL-Nujaimin/explainable-pneumonia-classifier)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Captum-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

> Research and portfolio project. Not a medical device and not for clinical use.

![Example explanations](results/examples.png)

<details><summary>Screenshot of the live demo (runs in the browser)</summary>

![Live demo](results/demo.png)

</details>

## Why this matters

In medical imaging, a heat map is often the only thing a clinician sees of the model's
reasoning. But a heat map can look plausible and still not reflect the model. So instead
of only showing pictures, this project **measures** how faithful each explanation is.

## Results

### Classifier (official test split, 624 images)

| AUC | Accuracy | Sensitivity | Specificity | Balanced accuracy |
|---|---|---|---|---|
| 0.976 | 0.918 | 0.918 | 0.919 | 0.918 |

Best validation AUC 0.997 at epoch 6 of 10.

### Faithfulness (deletion AUC, 300 test images, lower is better)

| Method | Deletion AUC | 95% bootstrap CI |
|---|---|---|
| Grad-CAM | 0.390 | [0.367, 0.413] |
| Integrated Gradients | 0.533 | [0.511, 0.553] |
| Random | 0.559 | [0.537, 0.581] |

Paired on the same images, Grad-CAM minus IG = -0.143
(95% CI [-0.160, -0.124]); Grad-CAM had the lower
deletion AUC on 79% of images.

![Deletion curves](results/deletion_curves.png)

### What the results say

1. **Grad-CAM is clearly more faithful than Integrated Gradients here.** Its deletion AUC is
   about 0.14 lower than IG's on the same images, and the 95% confidence interval of that
   difference stays well away from zero.
2. **IG is barely better than a random pixel ranking** (0.533 vs 0.559, with overlapping
   CIs). Its maps look detailed, but they mostly trace rib and clavicle edges, and deleting
   those pixels first hurts the model hardly more than deleting random ones. A heat map
   that looks sharp is not necessarily a faithful one.
3. **Deletion itself is a blunt tool.** Removing only 5% of pixels, even at random, drops
   the confidence from 0.95 to about 0.59. The black holes are out of distribution for
   the model, so part of every curve measures that artefact rather than lost evidence.
   This is why the comparison is made against a random control and not read in absolute
   terms. After about 35% deletion the Grad-CAM curve climbs back up, because the image
   approaches all-black and the model's output drifts towards its prediction for an
   empty image.
4. **Where the model looks.** In the examples, Grad-CAM highlights the lung fields for
   normal predictions, but for pneumonia it concentrates on the central chest and
   mediastinum. That may reflect real perihilar opacity, or a shortcut such as the heart
   shadow or patient size. This needs a check with a clinician before trusting the model,
   and finding questions like this is exactly what explanations are for.

## Method

| Step | Choice | Why |
|---|---|---|
| Data | PneumoniaMNIST (MedMNIST v2), 64x64, official splits 4,708 / 524 / 624 | public, small, reproducible on CPU |
| Imbalance | class-balanced sampling | training set is about 1 normal : 2.9 pneumonia |
| Model | ResNet-18 from scratch, 1-channel 3x3 stem, no max-pool | keeps an 8x8 `layer4` map so Grad-CAM has usable resolution |
| Training | AdamW, cosine LR, model selection on validation AUC | AUC is threshold- and balance-independent |
| Explanations | Grad-CAM on `layer4`, Integrated Gradients (64 steps, black baseline), random ranking as control | one coarse gradient-weighted method vs one axiomatic pixel-level method |
| Faithfulness | deletion curve (Petsiuk et al., 2018): remove most-important pixels first, track P(predicted class); report area under the curve with bootstrap 95% CIs and a paired test | lower AUC = explanation found the pixels the model depends on |

A full explanation of the code is in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Reproduce

```bash
git clone https://github.com/NFL-Nujaimin/explainable-pneumonia-classifier
cd explainable-pneumonia-classifier
pip install -r requirements.txt

python -m pytest -q          # smoke tests, no data needed
python train.py              # downloads PneumoniaMNIST (64 px), trains, writes results/metrics.json
python evaluate_xai.py       # Grad-CAM vs IG vs random, writes results/*.png and xai_metrics.json
python update_readme.py      # writes the numbers into the Results section
python export_space.py       # exports the model to ONNX and builds the browser demo in space/
cd space && python -m http.server   # open http://localhost:8000
```

## Project structure

```
xpc/            library code: data, model, metrics, explain, faithfulness
train.py        training and test evaluation
evaluate_xai.py faithfulness comparison and figures
export_space.py  ONNX export + pre-computed IG for the browser demo
space/          static web demo (deployed to Hugging Face Spaces)
docs/           code walkthrough
tests/          smoke tests
```

## Limitations

- Deletion replaces pixels with black, which creates out-of-distribution images. Part of
  the confidence drop can come from that artefact (see ROAR, Hooker et al., 2019).
- Integrated Gradients depends on the baseline. With a black baseline, black pixels can
  never receive attribution.
- 64x64 images are far below clinical resolution, and PneumoniaMNIST is pediatric data from
  a single source. Nothing here says how the model would behave on other hospitals' data.

## References

- J. Yang et al. MedMNIST v2. *Scientific Data*, 2023.
- D. Kermany et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 2018.
- R. Selvaraju et al. Grad-CAM. *ICCV*, 2017.
- M. Sundararajan, A. Taly, Q. Yan. Axiomatic attribution for deep networks. *ICML*, 2017.
- V. Petsiuk, A. Das, K. Saenko. RISE: Randomized input sampling for explanation of black-box models. *BMVC*, 2018.
- S. Hooker et al. A benchmark for interpretability methods in deep neural networks. *NeurIPS*, 2019.
- J. Adebayo et al. Sanity checks for saliency maps. *NeurIPS*, 2018.
- N. Kokhlikyan et al. Captum: A unified and generic model interpretability library for PyTorch. 2020.

## Data licence

PneumoniaMNIST is released under CC BY 4.0 by the MedMNIST team. This repository does not
redistribute the dataset; it is downloaded by `medmnist` at run time. The six example
images in the demo are taken from the public test split.

## Author

Naufal Nujaimin, Master's student in Information Sciences, Tohoku University.
GitHub [@NFL-Nujaimin](https://github.com/NFL-Nujaimin)
