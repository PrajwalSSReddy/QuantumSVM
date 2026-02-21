"""
Dimensionality Reduction Module
================================
PCA: 128 features → 8 principal components (matching 8-qubit system).
"""

import numpy as np
from sklearn.decomposition import PCA
from config import PCA_TARGET_DIM, RANDOM_SEED


def apply_pca(
    X: np.ndarray,
    n_components: int = PCA_TARGET_DIM,
    seed: int = RANDOM_SEED,
) -> tuple:
    """
    Apply PCA to reduce feature dimensionality.

    Args:
        X: Feature matrix of shape (n_samples, 128).
        n_components: Target dimension (default: 8).
        seed: Random seed for reproducibility.

    Returns:
        (X_pca, pca_model, explained_variance_ratios)
    """
    pca = PCA(n_components=n_components, random_state=seed)
    X_pca = pca.fit_transform(X)

    print(f"PCA: {X.shape[1]} → {n_components} components")
    print(f"Explained variance ratios: {pca.explained_variance_ratio_}")
    print(f"Total explained variance: {pca.explained_variance_ratio_.sum():.4f}")

    return X_pca, pca, pca.explained_variance_ratio_


if __name__ == "__main__":
    # Quick test with random data
    rng = np.random.RandomState(RANDOM_SEED)
    X_test = rng.randn(500, 128)
    X_pca, model, ratios = apply_pca(X_test)
    print(f"Output shape: {X_pca.shape}")
