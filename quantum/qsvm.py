"""
QSVM — Variational Quantum Classifier Wrapper
===============================================
Wraps Qiskit Machine Learning's VQC with:
- ZZFeatureMap (encoding)
- RealAmplitudes (ansatz)
- COBYLA optimizer (maxiter=200)
- Noisy Aer backend simulation
"""

import numpy as np
import time
from typing import Optional

from qiskit.algorithms.optimizers import COBYLA
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.utils.loss_functions import CrossEntropyLoss
from qiskit_aer.primitives import Sampler

from quantum.feature_map import create_feature_map
from quantum.ansatz import create_ansatz
from quantum.noise_model import build_noise_model, get_noisy_backend
from config import (
    OPTIMIZER_MAXITER,
    SHOTS_DEFAULT,
    RANDOM_SEED,
    N_QUBITS,
)


class QSVMClassifier:
    """
    Quantum Support Vector Machine using Variational Quantum Classification.

    This wraps Qiskit's VQC with the specified architecture:
    - ZZFeatureMap (reps=2) for data encoding
    - RealAmplitudes (reps=3, linear entanglement) as trainable ansatz
    - COBYLA classical optimizer
    - Noisy simulation via Aer with IBMQ Lima noise model
    """

    def __init__(
        self,
        n_qubits: int = N_QUBITS,
        maxiter: int = OPTIMIZER_MAXITER,
        shots: int = SHOTS_DEFAULT,
        seed: int = RANDOM_SEED,
        use_noise: bool = True,
    ):
        self.n_qubits = n_qubits
        self.maxiter = maxiter
        self.shots = shots
        self.seed = seed
        self.use_noise = use_noise

        self.feature_map = None
        self.ansatz = None
        self.vqc = None
        self.training_history = []
        self._build()

    def _build(self):
        """Construct the VQC pipeline."""
        print("=" * 60)
        print("Building QSVM Classifier")
        print("=" * 60)

        # 1. Feature map
        self.feature_map = create_feature_map(n_qubits=self.n_qubits)

        # 2. Ansatz
        self.ansatz = create_ansatz(n_qubits=self.n_qubits)

        # 3. Sampler (Primitive)
        if self.use_noise:
            noise_model = build_noise_model(n_qubits=self.n_qubits)
            sampler = Sampler(
                backend_options={"method": "automatic", "noise_model": noise_model},
                run_options={"shots": self.shots, "seed": self.seed}
            )
        else:
            sampler = Sampler(
                backend_options={"method": "automatic"},
                run_options={"shots": self.shots, "seed": self.seed}
            )

        # 5. Optimizer
        optimizer = COBYLA(maxiter=self.maxiter, tol=1e-6)

        # 6. Callback for training history
        self._objective_values = []

        def callback(weights, objective_value):
            self._objective_values.append(objective_value)
            if len(self._objective_values) % 20 == 0:
                print(f"  Iteration {len(self._objective_values)}: "
                      f"objective = {objective_value:.4f}")

        # 7. Build VQC
        self.vqc = VQC(
            feature_map=self.feature_map,
            ansatz=self.ansatz,
            loss="cross_entropy",
            optimizer=optimizer,
            sampler=sampler,
            callback=callback,
            initial_point=np.random.RandomState(self.seed).uniform(0, 2*np.pi, self.ansatz.num_parameters)
        )

        total_params = self.ansatz.num_parameters
        print(f"\nVQC built successfully:")
        print(f"  Trainable parameters: {total_params}")
        print(f"  Optimizer: COBYLA (maxiter={self.maxiter})")
        print(f"  Shots: {self.shots}")
        print(f"  Noise: {'IBMQ Lima model' if self.use_noise else 'Ideal'}")

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train the QSVM.

        Args:
            X_train: Training features, shape (n_samples, n_qubits).
            y_train: Binary labels, shape (n_samples,).
        """
        print(f"\nTraining QSVM on {X_train.shape[0]} samples...")
        start_time = time.time()

        # One-hot encode labels for VQC
        n_classes = len(np.unique(y_train))
        y_one_hot = np.eye(n_classes)[y_train.astype(int)]

        self.vqc.fit(X_train, y_one_hot)
        self.training_history = self._objective_values.copy()

        elapsed = time.time() - start_time
        print(f"Training complete in {elapsed:.1f}s "
              f"({len(self.training_history)} iterations)")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.vqc.predict(X)
        if proba.ndim == 2:
            return np.argmax(proba, axis=1)
        return (proba > 0.5).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute accuracy."""
        predictions = self.predict(X)
        return np.mean(predictions == y)

    def get_training_history(self) -> list:
        """Return the objective value history from training."""
        return self.training_history


# ──────────────────────────────────────────────
# Hinge loss evaluation (post-hoc metric)
# ──────────────────────────────────────────────
def compute_hinge_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute mean hinge loss.
    Labels are expected as {0, 1}, converted to {-1, +1} internally.
    """
    y_true_signed = 2 * y_true - 1  # {0,1} → {-1,+1}
    y_pred_signed = 2 * y_pred - 1
    losses = np.maximum(0, 1 - y_true_signed * y_pred_signed)
    return np.mean(losses)


if __name__ == "__main__":
    # Quick smoke test with random data
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.uniform(0, np.pi, (20, N_QUBITS))
    y = rng.randint(0, 2, 20)

    qsvm = QSVMClassifier(maxiter=5, shots=1024, use_noise=False)
    qsvm.fit(X[:15], y[:15])
    acc = qsvm.score(X[15:], y[15:])
    print(f"Test accuracy: {acc:.3f}")
