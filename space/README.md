---
title: Explainable Pneumonia Classifier
emoji: 🫁
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: In-browser pneumonia classifier with Grad-CAM vs IG
---

# Explainable Pneumonia Classifier

ResNet-18 trained on PneumoniaMNIST, running fully in the browser with ONNX Runtime Web.
Prediction and Grad-CAM are computed live; Integrated Gradients is pre-computed for the six examples.
Full code, training and the faithfulness evaluation: https://github.com/NFL-Nujaimin/explainable-pneumonia-classifier

**Research demo only. Not a medical device and not for clinical use.**

Data: MedMNIST v2 PneumoniaMNIST (CC BY 4.0), derived from Kermany et al., Cell 2018.
