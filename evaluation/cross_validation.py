"""
Cross-Validation Module
========================
Stratified 5-fold cross-validation evaluated over 10 independent runs.
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold
from evaluation.metrics import compute_metrics
from config import CV_N_FOLDS, CV_N_RUNS, RANDOM_SEED


def cross_validate_model(
    model_class,
    model_kwargs: dict,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = CV_N_FOLDS,
    n_runs: int = CV_N_RUNS,
    seed: int = RANDOM_SEED,
    model_name: str = "Model",
    has_predict_proba: bool = True,
) -> dict:
    """
    Perform stratified k-fold cross-validation over multiple runs.

    Args:
        model_class: Class with fit/predict/score interface.
        model_kwargs: Kwargs to pass to model constructor.
        X: Feature matrix.
        y: Labels.
        n_folds: Number of CV folds.
        n_runs: Number of independent runs.
        seed: Base random seed.
        model_name: Display name.
        has_predict_proba: Whether model supports predict_proba.

    Returns:
        Dict with mean ± std for each metric across all runs.
    """
    all_run_metrics = []

    for run in range(n_runs):
        run_seed = seed + run
        kf = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=run_seed,
        )

        fold_metrics = []
        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Build & train model
            kwargs = {**model_kwargs, "seed": run_seed} if "seed" in model_kwargs else model_kwargs.copy()
            if hasattr(model_class, "__init__"):
                model = model_class(**kwargs)
            else:
                model = model_class

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            y_proba = None
            if has_predict_proba:
                try:
                    y_proba = model.predict_proba(X_test)
                except Exception:
                    y_proba = None

            m = compute_metrics(y_test, y_pred, y_proba, model_name)
            fold_metrics.append(m)

        # Average across folds for this run
        run_avg = _average_metrics(fold_metrics, model_name)
        all_run_metrics.append(run_avg)

        if (run + 1) % 2 == 0 or run == 0:
            print(f"  Run {run+1}/{n_runs}: "
                  f"accuracy={run_avg['accuracy']:.4f}, "
                  f"f1={run_avg['f1']:.4f}")

    # Aggregate across all runs
    final = _aggregate_runs(all_run_metrics, model_name)
    return final


def _average_metrics(metrics_list: list, model_name: str) -> dict:
    """Average metrics across folds."""
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "hinge_loss"]
    avg = {"model": model_name}
    for key in keys:
        values = [m[key] for m in metrics_list]
        avg[key] = np.mean(values)
    return avg


def _aggregate_runs(run_metrics: list, model_name: str) -> dict:
    """Compute mean ± std across runs."""
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "hinge_loss"]
    result = {"model": model_name}
    for key in keys:
        values = [m[key] for m in run_metrics]
        result[key] = np.mean(values)
        result[f"{key}_std"] = np.std(values)
    return result


def print_cv_results(results: dict):
    """Pretty-print cross-validation results with confidence intervals."""
    print(f"\n{'═' * 50}")
    print(f"  {results['model']} — {CV_N_FOLDS}-fold CV × {CV_N_RUNS} runs")
    print(f"{'═' * 50}")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "hinge_loss"]:
        mean = results[key]
        std = results.get(f"{key}_std", 0)
        print(f"  {key:<12}: {mean:.4f} ± {std:.4f}")
