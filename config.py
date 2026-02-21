"""
QSVM Financial Market Prediction — Central Configuration
=========================================================
All hyperparameters, noise parameters, and constants from the technical spec.
"""

import numpy as np

# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Data Pipeline
# ──────────────────────────────────────────────
# Stocks
N_STOCKS = 50
STOCK_START = "2019-01-01"
STOCK_END = "2023-12-31"

# Crypto
N_CRYPTO = 10
CRYPTO_START = "2020-01-01"
CRYPTO_END = "2023-12-31"

# Forex
N_FOREX_PAIRS = 8
FOREX_START = "2020-01-01"
FOREX_END = "2023-12-31"

# FRED Economic Indicators
N_FRED_INDICATORS = 16
FRED_START = "2010-01-01"
FRED_END = "2023-12-31"

# Feature dimensions
TOTAL_FEATURE_DIM = 128
PCA_TARGET_DIM = 8  # matches 8-qubit system

# ──────────────────────────────────────────────
# Quantum Circuit Parameters
# ──────────────────────────────────────────────
N_QUBITS = 8

# ZZFeatureMap (fixed, non-trainable)
FEATURE_MAP_REPS = 2

# RealAmplitudes Ansatz (trainable)
ANSATZ_REPS = 3
ANSATZ_ENTANGLEMENT = "linear"  # nearest-neighbor

# ──────────────────────────────────────────────
# Noise Model (IBMQ Lima derived)
# ──────────────────────────────────────────────
T1_US = 100.0          # T1 relaxation (μs)
T2_US = 50.0           # T2 dephasing (μs)
SINGLE_GATE_ERROR = 0.001   # 0.1%
TWO_QUBIT_GATE_ERROR = 0.01  # 1.0%
READOUT_ERROR = 0.02         # 2.0%
GATE_TIME_NS = 35            # gate time in nanoseconds
GATE_TIME_US = GATE_TIME_NS / 1000.0  # converted to μs for noise calcs

# ──────────────────────────────────────────────
# Training & Optimization
# ──────────────────────────────────────────────
OPTIMIZER_NAME = "COBYLA"
OPTIMIZER_MAXITER = 200
LOSS_FUNCTION = "cross_entropy"  # VQC built-in; hinge evaluated separately

# Measurement shots
SHOTS_MIN = 1024
SHOTS_MAX = 8192
SHOTS_DEFAULT = 1024

# ──────────────────────────────────────────────
# Classical Baselines
# ──────────────────────────────────────────────
# SVM
SVM_KERNEL = "rbf"
SVM_C_GRID = [0.1, 1, 10, 100, 1000]

# Random Forest
RF_N_ESTIMATORS = 200

# LSTM
LSTM_HIDDEN_UNITS = 128
LSTM_N_LAYERS = 2
LSTM_EPOCHS = 100
LSTM_BATCH_SIZE = 32

# ──────────────────────────────────────────────
# Cross-Validation
# ──────────────────────────────────────────────
CV_N_FOLDS = 5
CV_N_RUNS = 10

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
RESULTS_DIR = "results"
