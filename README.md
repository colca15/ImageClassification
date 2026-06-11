# Image Classification

---

## Overview

This repository contains a model to classify 32×32 RGB images into 10 categories using a training set of 50,000 labeled images and a test set of 10,000 images.

Our approach has two parts:

- **Traditional ML:** Extract handcrafted features (HOG, LBP, GLCM, color histograms, and color moments), apply PCA for dimensionality reduction, then train four classifiers and combine them via soft-voting.
- **Deep Learning (PyTorch):** Using the same pre-extracted features, train a 3-layer feedforward neural network (FNN) with PyTorch, achieving higher accuracy than the ensemble method.

---

## Repository Structure

```
.
├── Image Classification.ipynb       # Main notebook — feature extraction, training, prediction
├── dataset_improved.npz             # Pre-extracted features (generated, ~520 MB)
├── data/
│   ├── train_ims/                   # 50,000 training images
│   ├── test_ims/                    # 10,000 test images
│   ├── train.csv                    # Training labels
│   ├── test.csv                     # Test image list
└── .gitignore
```

---

## Pipeline

1. **Feature Extraction** — For each image, compute:
   - **HOG** — oriented gradient histograms (9 orientations, 4×4 cells, 2×2 blocks)
   - **Color histogram** — 32-bin histograms per RGB channel
   - **LBP** — uniform local binary patterns (8 points, radius 1)
   - **Color moments** — mean, std, skewness for RGB and HSV channels
   - **GLCM** — contrast, dissimilarity, homogeneity, energy, correlation (2 distances, 4 angles)
   - **Total feature vector:** 1,927 dimensions

2. **Data Augmentation** — Each training image is augmented with random horizontal flips, small rotations (±10°), brightness/contrast jitter, and mild Gaussian blur.

3. **Standardization** — Features are standardized with `StandardScaler`.

4. **Dimensionality Reduction** — PCA reduces the feature space to 357 components (retaining 80% explained variance).

5. **Model Training** — Each model is tuned with `GridSearchCV`:
   - **Logistic Regression** — C = 0.1, L-BFGS solver
   - **SVM** — RBF kernel, C = 10, γ = 0.001
   - **Random Forest** — 800 trees, max depth 20
   - **XGBoost** — 500 estimators, learning rate 0.1, max depth 8

6. **Ensemble** — Soft-voting `VotingClassifier` combines all four models.

7. **Prediction** — The ensemble model generates final predictions, written to `final_submission.csv`.

8. **PyTorch Deep Learning (FNN)** — As an alternative approach, a feedforward neural network is trained on the same PCA-reduced features:
   - Load pre-extracted features from `dataset_improved.npz`
   - Standardize with `StandardScaler` and reduce to 357 dimensions with PCA (80% variance)
   - Split into 90% training / 10% validation sets
   - 3-layer architecture: 357 → 256 → 256 → 10, with ReLU activations and Dropout (0.1 / 0.7)
   - Train for 20 epochs with SGD (lr=0.2), CrossEntropyLoss, batch size 250

---

## Results

Accuracy on the 10% validation split (5,000 samples):

| Model | Accuracy |
|---|---|
| Logistic Regression | 55.29% |
| SVM (RBF kernel) | 66.64% |
| Random Forest | 52.64% |
| XGBoost | 60.32% |
| Majority Vote (Ensemble) | 62.84% |
| FNN (PyTorch, 3-layer) | 72.36% |

SVM achieved the highest single-model accuracy among traditional ML models. The FNN trained with PyTorch outperformed all traditional models and the ensemble. The soft-voting ensemble traded off peak accuracy for robustness.

---

## Dependencies

**Core (required for the main notebook):**

- `numpy`, `pandas`
- `scikit-learn`
- `xgboost`
- `scikit-image`
- `Pillow`
- `tqdm`
- `torch`

**Supplementary (for the PyTorch tutorial notebooks):**

- `d2l`
- `matplotlib`

---

## How to Run

### Quick start (skip feature extraction)

1. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn xgboost scikit-image Pillow tqdm torch
   ```

2. Ensure `dataset_improved.npz` is in the project root.

3. Open `Image Classification.ipynb`, jump to the cell that loads from `.npz`, and run from there through the end to run both the traditional ML and PyTorch DL pipelines.

### Full pipeline (extract features from scratch)

1. Install all dependencies.

2. Place the datasets in `data/`:
   - `data/train_ims/` — training images
   - `data/test_ims/` — test images
   - `data/train.csv` — training labels
   - `data/test.csv` — test file list

3. Run all cells in `Image Classification.ipynb` sequentially.

   > **Note:** Feature extraction + augmentation takes approximately 18 minutes on 50,000 images.
