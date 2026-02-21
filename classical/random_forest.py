"""
Classical Baseline: Random Forest
==================================
100-tree Random Forest classifier.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from config import RF_N_ESTIMATORS, RANDOM_SEED


class RandomForestBaseline:
    """Random Forest with 100 trees."""

    def __init__(
        self,
        n_estimators: int = RF_N_ESTIMATORS,
        seed: int = RANDOM_SEED,
    ):
        self.n_estimators = n_estimators
        self.seed = seed
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the Random Forest."""
        self.model.fit(X_train, y_train)
        print(f"Random Forest trained: {self.n_estimators} trees, "
              f"train accuracy: {self.model.score(X_train, y_train):.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return self.model.score(X, y)

    def feature_importances(self) -> np.ndarray:
        return self.model.feature_importances_


if __name__ == "__main__":
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.randn(200, 8)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    rf = RandomForestBaseline()
    rf.fit(X[:150], y[:150])
    print(f"Test accuracy: {rf.score(X[150:], y[150:]):.3f}")
