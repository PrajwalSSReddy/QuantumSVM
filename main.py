#!/usr/bin/env python3
"""
QSVM Financial Market Prediction — Main Pipeline
===================================================
Entry point that orchestrates the full pipeline:
1. Data fetching & preprocessing
2. Feature engineering (128 features)
3. PCA dimensionality reduction (128 → 8)
4. QSVM training with noisy simulation
5. Classical baseline training (SVM, RF, LSTM)
6. Evaluation & comparison
7. Visualization

Usage:
    python main.py
    python main.py --quick     # reduced iterations for smoke test
"""

import sys
import os
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    RANDOM_SEED,
    N_QUBITS,
    OPTIMIZER_MAXITER,
    SHOTS_DEFAULT,
    PCA_TARGET_DIM,
    TOTAL_FEATURE_DIM,
    RESULTS_DIR,
)


def main(quick_mode: bool = False):
    """
    Run the complete QSVM pipeline.

    Args:
        quick_mode: If True, use reduced iterations for testing.
    """
    total_start = time.time()
    np.random.seed(RANDOM_SEED)

    # Adjust parameters for quick mode
    maxiter = 10 if quick_mode else OPTIMIZER_MAXITER
    shots = 1024 if quick_mode else SHOTS_DEFAULT

    print("╔" + "═" * 58 + "╗")
    print("║   QSVM Financial Market Prediction Pipeline              ║")
    print("║   Quantum Support Vector Machine vs Classical Baselines   ║")
    print("╚" + "═" * 58 + "╝")
    print(f"\nMode: {'QUICK (reduced iterations)' if quick_mode else 'FULL'}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Qubits: {N_QUBITS}")
    print(f"Optimizer iterations: {maxiter}")
    print(f"Shots: {shots}")

    # ═══════════════════════════════════════════
    # PHASE 1: Data Fetching
    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PHASE 1: Data Fetching")
    print("=" * 60)

    from data.fetch_data import fetch_all_data
    data = fetch_all_data(seed=RANDOM_SEED)

    for name, df in data.items():
        print(f"  {name:>8}: {df.shape[0]:>6} rows × {df.shape[1]} cols")

    # ═══════════════════════════════════════════
    # PHASE 2: Feature Engineering
    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PHASE 2: Feature Engineering (→ 128 features)")
    print("=" * 60)

    from data.feature_engineering import build_all_features
    X_raw, y, dates = build_all_features(
        data["stocks"], data["crypto"], data["forex"], data["fred"]
    )
    print(f"  Feature matrix: {X_raw.shape}")
    print(f"  Labels shape:   {y.shape}")
    print(f"  Class balance:  {y.mean():.3f} (fraction positive)")
    assert X_raw.shape[1] == TOTAL_FEATURE_DIM, \
        f"Expected {TOTAL_FEATURE_DIM} features, got {X_raw.shape[1]}"

    # ═══════════════════════════════════════════
    # PHASE 3: Preprocessing
    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PHASE 3: Preprocessing")
    print("=" * 60)

    from data.preprocessing import full_preprocessing_pipeline
    X_processed, std_scaler, mm_scaler = full_preprocessing_pipeline(X_raw)
    print(f"  Preprocessed shape: {X_processed.shape}")
    print(f"  Value range: [{X_processed.min():.3f}, {X_processed.max():.3f}]")

    # ═══════════════════════════════════════════
    # PHASE 4: PCA Dimensionality Reduction
    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print(f"PHASE 4: PCA ({TOTAL_FEATURE_DIM} → {PCA_TARGET_DIM})")
    print("=" * 60)

    from data.dimensionality_reduction import apply_pca
    X_pca, pca_model, pca_variance = apply_pca(X_processed, PCA_TARGET_DIM)
    print(f"  PCA output shape: {X_pca.shape}")

    # Re-scale PCA output to [0, π] for quantum encoding
    from sklearn.preprocessing import MinMaxScaler
    pca_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_quantum = pca_scaler.fit_transform(X_pca)

    # ═══════════════════════════════════════════
    # PHASE 5: Train/Test Split
    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PHASE 5: Train/Test Split")
    print("=" * 60)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_quantum, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Training: {X_train.shape[0]} samples")
    print(f"  Testing:  {X_test.shape[0]} samples")
    print(f"  Train class balance: {y_train.mean():.3f}")
    print(f"  Test class balance:  {y_test.mean():.3f}")

    # Limit samples for quantum (it's slow)
    max_quantum_samples = 80 if quick_mode else 200
    if X_train.shape[0] > max_quantum_samples:
        q_idx = np.random.RandomState(RANDOM_SEED).choice(
            X_train.shape[0], max_quantum_samples, replace=False
        )
        X_train_q = X_train[q_idx]
        y_train_q = y_train[q_idx]
        print(f"  Quantum training subset: {X_train_q.shape[0]} samples")
    else:
        X_train_q = X_train
        y_train_q = y_train

    max_quantum_test = 40 if quick_mode else 100
    if X_test.shape[0] > max_quantum_test:
        qt_idx = np.random.RandomState(RANDOM_SEED + 1).choice(
            X_test.shape[0], max_quantum_test, replace=False
        )
        X_test_q = X_test[qt_idx]
        y_test_q = y_test[qt_idx]
    else:
        X_test_q = X_test
        y_test_q = y_test

    # ═══════════════════════════════════════════
    # PHASE 6: Model Training
    # ═══════════════════════════════════════════
    all_metrics = []
    roc_data = {}
    cm_data = {}

    from evaluation.metrics import compute_metrics, print_metrics

    # ─── 6a: QSVM ───
    print("\n" + "=" * 60)
    print("PHASE 6a: Training QSVM (Variational Quantum Classifier)")
    print("=" * 60)

    from quantum.qsvm import QSVMClassifier, compute_hinge_loss

    qsvm = QSVMClassifier(
        n_qubits=N_QUBITS,
        maxiter=maxiter,
        shots=shots,
        seed=RANDOM_SEED,
        use_noise=True,
    )
    qsvm.fit(X_train_q, y_train_q)

    y_pred_qsvm = qsvm.predict(X_test_q)
    qsvm_metrics = compute_metrics(y_test_q, y_pred_qsvm, model_name="QSVM")
    qsvm_metrics["hinge_loss"] = compute_hinge_loss(y_test_q, y_pred_qsvm)
    all_metrics.append(qsvm_metrics)
    cm_data["QSVM"] = qsvm_metrics["confusion_matrix"]
    print_metrics(qsvm_metrics)

    qsvm_history = qsvm.get_training_history()

    # ─── 6b: Classical SVM ───
    print("\n" + "=" * 60)
    print("PHASE 6b: Training Classical SVM (RBF Kernel)")
    print("=" * 60)

    from classical.svm_baseline import SVMBaseline
    svm = SVMBaseline()
    svm.fit(X_train, y_train)

    y_pred_svm = svm.predict(X_test)
    y_proba_svm = svm.predict_proba(X_test)
    svm_metrics = compute_metrics(y_test, y_pred_svm, y_proba_svm, "Classical SVM")
    all_metrics.append(svm_metrics)
    roc_data["Classical SVM"] = (y_test, y_proba_svm)
    cm_data["Classical SVM"] = svm_metrics["confusion_matrix"]
    print_metrics(svm_metrics)

    # ─── 6c: Random Forest ───
    print("\n" + "=" * 60)
    print("PHASE 6c: Training Random Forest")
    print("=" * 60)

    from classical.random_forest import RandomForestBaseline
    rf = RandomForestBaseline()
    rf.fit(X_train, y_train)

    y_pred_rf = rf.predict(X_test)
    y_proba_rf = rf.predict_proba(X_test)
    rf_metrics = compute_metrics(y_test, y_pred_rf, y_proba_rf, "Random Forest")
    all_metrics.append(rf_metrics)
    roc_data["Random Forest"] = (y_test, y_proba_rf)
    cm_data["Random Forest"] = rf_metrics["confusion_matrix"]
    print_metrics(rf_metrics)

    # ─── 6d: LSTM ───
    print("\n" + "=" * 60)
    print("PHASE 6d: Training LSTM")
    print("=" * 60)

    from classical.lstm_baseline import LSTMBaseline
    lstm_epochs = 10 if quick_mode else 50
    lstm = LSTMBaseline(input_dim=N_QUBITS, epochs=lstm_epochs)
    lstm.fit(X_train, y_train, X_test, y_test)

    y_pred_lstm = lstm.predict(X_test)
    y_proba_lstm = lstm.predict_proba(X_test)
    lstm_metrics = compute_metrics(y_test, y_pred_lstm, y_proba_lstm, "LSTM")
    all_metrics.append(lstm_metrics)
    roc_data["LSTM"] = (y_test, y_proba_lstm)
    cm_data["LSTM"] = lstm_metrics["confusion_matrix"]
    print_metrics(lstm_metrics)

    # ═══════════════════════════════════════════
    # PHASE 7: Comparison Table
    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PHASE 7: Model Comparison")
    print("=" * 60)

    from evaluation.metrics import compare_models
    compare_models(all_metrics)

    # ═══════════════════════════════════════════
    # PHASE 8: Visualization
    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PHASE 8: Generating Plots")
    print("=" * 60)

    from visualization.plots import generate_all_plots
    generate_all_plots(
        all_metrics=all_metrics,
        roc_data=roc_data,
        cm_data=cm_data,
        pca_variance=pca_variance,
        qsvm_history=qsvm_history,
    )

    # ═══════════════════════════════════════════
    # PHASE 9: Save Results
    # ═══════════════════════════════════════════
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Save metrics to CSV
    metrics_df = pd.DataFrame([
        {k: v for k, v in m.items() if k != "confusion_matrix"}
        for m in all_metrics
    ])
    metrics_path = os.path.join(RESULTS_DIR, "metrics_comparison.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics saved to: {metrics_path}")

    # Final summary
    total_time = time.time() - total_start
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║   Pipeline Complete!                                     ║")
    print("╚" + "═" * 58 + "╝")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Results saved in: {RESULTS_DIR}/")
    print(f"  - metrics_comparison.csv")
    print(f"  - model_comparison.png")
    print(f"  - roc_curves.png")
    print(f"  - confusion_matrices.png")
    print(f"  - pca_explained_variance.png")
    print(f"  - convergence_qsvm.png")
    print(f"  - hinge_loss_comparison.png")

    return all_metrics


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    main(quick_mode=quick)
