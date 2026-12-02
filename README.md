# Ejection Fraction Estimation Using EchoNet-Dynamic

## Project Overview

This project studies how deep learning can be used to estimate left ventricular ejection fraction (EF) from echocardiography videos.

## Research Question

How do temporal video information, input frame count, and transfer learning affect the accuracy of deep learning models in estimating left ventricular ejection fraction from echocardiography videos using the EchoNet-Dynamic dataset?

## Dataset

We are using the EchoNet-Dynamic dataset, which contains 10,030 echocardiography videos with corresponding cardiac measurements.

Dataset: https://echonet.github.io/dynamic/

## Research Objectives

- Study the effect of temporal information on EF prediction.
- Compare different numbers of input frames.
- Compare pretrained models with models trained from scratch.
- Evaluate model performance using MAE, RMSE, and R².

## Tools and Technologies

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- NVIDIA A10 GPU

## Methodology

We plan to use the R(2+1)D-18 video classification architecture and adapt it for EF regression. Different experimental settings will be compared using the same dataset splits.

## Project Status

The dataset and GPU environment are available. Previous baseline implementations are being reviewed for use in this project. Controlled experiments and performance comparisons are planned.

## Reference

Ouyang et al. (2020). Video-based AI for beat-to-beat assessment of cardiac function. Nature.

https://doi.org/10.1038/s41586-020-2145-8
