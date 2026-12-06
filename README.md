<<<<<<< HEAD

# Face Mask Classification Using Machine Learning and CNN

## Project Overview

This project classifies cropped facial images into two categories:
- With Mask
- Without Mask

The project compares a Logistic Regression baseline with a
Convolutional Neural Network (CNN).

## Dataset

- Original Images: 853
- Annotated Faces: 4,072
- Clean Cropped Faces: 1,783

The dataset was divided into:
- Training: 1,214
- Validation: 297
- Testing: 272

## Models

1. Logistic Regression
2. Convolutional Neural Network (CNN)

## Test Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 90.07% |
| CNN | 94.85% |

## Error Analysis

CNN test errors:
- False Positives: 6
- False Negatives: 8

## Background Sensitivity

The CNN was tested using different border replacement
conditions to investigate sensitivity to image context.

## Technologies

- Python 3.13
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Torchvision
- Matplotlib
- Jupyter Notebook

## Project Files

- Jupyter Notebook
- Python source code
- Final report
- Experiment screenshots

## Limitations

The dataset does not provide person identity labels.
The background intervention also indicates that the model
is sensitive to image context.

This project is an academic coursework experiment.
=======
# Face-Mask-Classification
Face Mask Classification using Logistic Regression and CNN with Model Evaluation, Error Analysis and Background Sensitivity Experiments.
>>>>>>> 2b07a50f05df6a9a22bddff132967d9f5c1e4dda
