"""
Visualization Module
====================
Generate comparison plots, ROC curves, confusion matrices,
PCA variance plot, and training convergence curves.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from config import RESULTS_DIR


# Style configuration
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
FIGSIZE = (10, 6)
DPI = 150


def ensure_results_dir():
    """Create results directory if needed."""
    os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_model_comparison(all_metrics: list, save: bool = True):
    """
    Bar chart comparing models across accuracy, F1, and AUC.
    """
    ensure_results_dir()

    models = [m["model"] for m in all_metrics]
    metrics_names = ["accuracy", "f1", "roc_auc"]
    labels = ["Accuracy", "F1 Score", "ROC-AUC"]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)

    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    for i, (metric, label, color) in enumerate(zip(metrics_names, labels, colors)):
        values = [m[metric] for m in all_metrics]
        errors = [m.get(f"{metric}_std", 0) for m in all_metrics]
        bars = ax.bar(x + i * width, values, width, label=label,
                      color=color, alpha=0.85, yerr=errors, capsize=4)

        # Value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("QSVM vs Classical Baselines — Performance Comparison",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, fontsize=10)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "model_comparison.png")
        plt.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()


def plot_roc_curves(roc_data: dict, save: bool = True):
    """
    Overlay ROC curves for all models.

    Args:
        roc_data: {model_name: (y_true, y_proba)}
    """
    ensure_results_dir()

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    colors = ["#E91E63", "#2196F3", "#4CAF50", "#FF9800"]

    for idx, (model_name, (y_true, y_proba)) in enumerate(roc_data.items()):
        if y_proba is not None:
            if y_proba.ndim == 2:
                y_proba = y_proba[:, 1]
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            roc_auc = auc(fpr, tpr)
            color = colors[idx % len(colors)]
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"{model_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "roc_curves.png")
        plt.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()


def plot_confusion_matrices(cm_data: dict, save: bool = True):
    """
    Plot confusion matrices for all models in a grid.

    Args:
        cm_data: {model_name: confusion_matrix_array}
    """
    ensure_results_dir()

    n_models = len(cm_data)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4), dpi=DPI)
    if n_models == 1:
        axes = [axes]

    cmap = sns.color_palette("Blues", as_cmap=True)

    for ax, (model_name, cm) in zip(axes, cm_data.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                    xticklabels=["Down", "Up"], yticklabels=["Down", "Up"],
                    cbar=False, annot_kws={"fontsize": 14, "fontweight": "bold"})
        ax.set_title(model_name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)

    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "confusion_matrices.png")
        plt.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()


def plot_pca_variance(explained_variance: np.ndarray, save: bool = True):
    """Plot PCA explained variance ratios."""
    ensure_results_dir()

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)

    components = range(1, len(explained_variance) + 1)
    cumulative = np.cumsum(explained_variance)

    ax.bar(components, explained_variance, alpha=0.7, color="#2196F3",
           label="Individual", edgecolor="white")
    ax.plot(components, cumulative, "o-", color="#E91E63", lw=2,
            markersize=8, label="Cumulative")

    ax.set_xlabel("Principal Component", fontsize=12)
    ax.set_ylabel("Explained Variance Ratio", fontsize=12)
    ax.set_title("PCA Explained Variance — 128 → 8 Components",
                 fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=11)
    ax.set_xticks(list(components))
    ax.grid(axis="y", alpha=0.3)

    # Annotate total
    ax.text(len(explained_variance), cumulative[-1] + 0.02,
            f"Total: {cumulative[-1]:.1%}", fontsize=10, fontweight="bold",
            ha="center", color="#E91E63")

    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "pca_explained_variance.png")
        plt.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()


def plot_training_convergence(
    history: list,
    model_name: str = "QSVM",
    save: bool = True,
):
    """Plot training objective value convergence."""
    ensure_results_dir()

    if not history:
        print(f"No training history for {model_name}")
        return

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)

    iterations = range(1, len(history) + 1)
    ax.plot(iterations, history, "-", color="#E91E63", lw=2, alpha=0.8)

    # Smoothed line
    if len(history) > 10:
        window = min(20, len(history) // 5)
        smoothed = np.convolve(history, np.ones(window) / window, mode="valid")
        ax.plot(range(window, len(history) + 1), smoothed, "--",
                color="#2196F3", lw=2, label=f"Smoothed (window={window})")
        ax.legend(fontsize=10)

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Objective Value", fontsize=12)
    ax.set_title(f"{model_name} — Training Convergence",
                 fontsize=14, fontweight="bold", pad=15)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, f"convergence_{model_name.lower().replace(' ', '_')}.png")
        plt.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()


def plot_hinge_loss_comparison(all_metrics: list, save: bool = True):
    """Bar chart of hinge loss across models."""
    ensure_results_dir()

    fig, ax = plt.subplots(figsize=(8, 5), dpi=DPI)

    models = [m["model"] for m in all_metrics]
    hinge_values = [m.get("hinge_loss", 0) for m in all_metrics]
    hinge_stds = [m.get("hinge_loss_std", 0) for m in all_metrics]

    colors = ["#E91E63", "#2196F3", "#4CAF50", "#FF9800"]
    bars = ax.bar(models, hinge_values, color=colors[:len(models)],
                  alpha=0.85, yerr=hinge_stds, capsize=5, edgecolor="white")

    for bar, val in zip(bars, hinge_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Hinge Loss", fontsize=12)
    ax.set_title("Hinge Loss Comparison", fontsize=14, fontweight="bold", pad=15)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "hinge_loss_comparison.png")
        plt.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()


def generate_all_plots(
    all_metrics: list,
    roc_data: dict,
    cm_data: dict,
    pca_variance: np.ndarray,
    qsvm_history: list = None,
):
    """Generate all visualization plots."""
    print("\n" + "=" * 50)
    print("Generating Visualization Plots")
    print("=" * 50)

    plot_model_comparison(all_metrics)
    plot_roc_curves(roc_data)
    plot_confusion_matrices(cm_data)
    plot_pca_variance(pca_variance)
    plot_hinge_loss_comparison(all_metrics)

    if qsvm_history:
        plot_training_convergence(qsvm_history, "QSVM")

    print(f"\nAll plots saved to '{RESULTS_DIR}/'")
