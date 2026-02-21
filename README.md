# QSVM Financial Market Prediction

A complete Quantum Machine Learning pipeline for financial market prediction, building a **Quantum Support Vector Machine (QSVM)** to forecast market direction using data from multiple financial domains.

## Overview
This project compares a Variational Quantum Classifier (VQC) using Qiskit against three classical baselines (RBF SVM, Random Forest, and LSTM) on a rich, 128-dimensional synthetic dataset spanning Stocks, Crypto, Forex, and Macroeconomic indicators.

### Architecture Highlights
- **Data**: 50 Stocks, 10 Cryptocurrencies, 8 Forex pairs, 16 FRED indicators.
- **Features**: 128 standardized features (Technical indicators, MACD, RSI, rolling stats, cross-asset correlations).
- **Quantum Circuit**:
  - PCA dimensionality reduction from 128 → 8 components.
  - `ZZFeatureMap` (8 qubits, `reps=2`) for data encoding.
  - `RealAmplitudes` (`reps=3`, linear entanglement) as the trainable ansatz.
- **Noise Model**: IBMQ Lima-derived custom noise model built with exact $T_1$, $T_2$, and gate error parameters.
- **Training**: COBYLA optimizer (200 max iterations) with cross-entropy loss and post-hoc hinge loss evaluation.
- **Evaluation**: Stratified 5-fold CV over 10 independent runs (Accuracy, Precision, Recall, F1, ROC-AUC).

## Setup instructions

This project requires **Python 3.10 to 3.12**. Qiskit Aer 0.12/0.13 lacks pre-compiled wheels for Python 3.13+, which may lead to build failures during installation.

**Using `uv` (Recommended):**
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Running the Pipeline

The main entry point handles everything from data generation to visualization.

```bash
# Full execution (This may take 10-30 minutes due to quantum simulation)
source .venv/bin/activate
python main.py

# Quick smoke test with reduced iterations and samples
python main.py --quick
```

## Outputs

After running the pipeline, check the `results/` folder for:
1. `metrics_comparison.csv`
2. `model_comparison.png` 
3. `roc_curves.png`
4. `confusion_matrices.png`
5. `pca_explained_variance.png`
6. `convergence_qsvm.png`
7. `hinge_loss_comparison.png`
