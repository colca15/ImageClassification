# COMP3314 — Image Classification

**Team:** Lin Zhongxi & Song Kening  
**Course:** COMP3314, University of Hong Kong, Spring 2025

---

## Overview

This repository contains our solution for the COMP3314 Assignment 3 Kaggle competition. The task is to classify 32×32 RGB images into 10 categories using a training set of 50,000 labeled images and a test set of 10,000 images.

Our approach combines classical feature extraction techniques with an ensemble of machine learning models: we extract handcrafted features (HOG, LBP, GLCM, color histograms, and color moments), apply PCA for dimensionality reduction, then train four classifiers and combine them via soft-voting.

---

## Repository Structure

```
.
├── Image Classification.ipynb       # Main notebook — feature extraction, training, prediction
├── PyTorch Basics.ipynb             # Supplementary: PyTorch tensor & autograd tutorial
├── Neural Networks.ipynb            # Supplementary: linear regression with PyTorch
├── PyTorch d2l Matplotlib.ipynb     # Supplementary: matplotlib utilities (d2l book)
├── COMP3314 Assignment 3 Report.pdf # Project report
├── final_submission.csv             # Kaggle submission output
├── dataset_improved.npz             # Pre-extracted features (generated, ~520 MB)
├── data/
│   ├── train_ims/                   # 50,000 training images
│   ├── test_ims/                    # 10,000 test images
│   ├── train.csv                    # Training labels
│   ├── test.csv                     # Test image list
│   └── house_tiny.csv               # Sample CSV for the PyTorch Basics notebook
└── .gitignore
```

---

## Pipeline

1. **Feature Extraction** — For each image, we compute:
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

7. **Prediction** — Final predictions are written to `final_submission.csv`.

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

SVM achieved the highest single-model accuracy. The soft-voting ensemble traded off peak accuracy for robustness.

---

## Dependencies

**Core (required for the main notebook):**

- `numpy`, `pandas`
- `scikit-learn`
- `xgboost`
- `scikit-image`
- `Pillow`
- `tqdm`

**Supplementary (for the PyTorch tutorial notebooks):**

- `torch`
- `d2l`
- `matplotlib`

---

## How to Run

### Quick start (skip feature extraction)

1. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn xgboost scikit-image Pillow tqdm
   ```

2. Ensure `dataset_improved.npz` is in the project root.

3. Open `Image Classification.ipynb`, jump to the cell that loads from `.npz`, and run from there through the end.

### Full pipeline (extract features from scratch)

1. Install all dependencies.

2. Place the datasets in `data/`:
   - `data/train_ims/` — training images
   - `data/test_ims/` — test images
   - `data/train.csv` — training labels
   - `data/test.csv` — test file list

3. Run all cells in `Image Classification.ipynb` sequentially.

   > **Note:** Feature extraction + augmentation takes approximately 18 minutes on 50,000 images.

---

## Team

- **Lin Zhongxi** & **Song Kening**
- University of Hong Kong — COMP3314, Spring 2025
