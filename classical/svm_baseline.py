"""
Classical Baseline: SVM
========================
RBF kernel SVM with grid search over C ∈ {0.1, 1, 10, 100}.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from config import SVM_KERNEL, SVM_C_GRID, CV_N_FOLDS, RANDOM_SEED


class SVMBaseline:
    """RBF-kernel SVM with hyperparameter grid search."""

    def __init__(
        self,
        kernel: str = SVM_KERNEL,
        c_grid: list = None,
        n_folds: int = CV_N_FOLDS,
        seed: int = RANDOM_SEED,
    ):
        self.kernel = kernel
        self.c_grid = c_grid or SVM_C_GRID
        self.n_folds = n_folds
        self.seed = seed
        self.model = None
        self.best_params = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train SVM with grid search cross-validation.
        """
        param_grid = {"C": self.c_grid, "gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1]}
        cv = StratifiedKFold(n_splits=self.n_folds, shuffle=True,
                             random_state=self.seed)

        grid_search = GridSearchCV(
            SVC(kernel=self.kernel, random_state=self.seed, probability=True),
            param_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=0,
        )
        grid_search.fit(X_train, y_train)

        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        print(f"SVM best params: {self.best_params}, "
              f"best CV score: {grid_search.best_score_:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return self.model.score(X, y)


if __name__ == "__main__":
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.randn(200, 8)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    svm = SVMBaseline()
    svm.fit(X[:150], y[:150])
    print(f"Test accuracy: {svm.score(X[150:], y[150:]):.3f}")
