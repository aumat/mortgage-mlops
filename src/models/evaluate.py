import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def compute_metrics(y_true, y_pred, y_prob=None):
    """
    Compute all relevant classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities for positive class (optional)
                Required for ROC-AUC. Pass None if model lacks predict_proba.

    Returns:
        dict of metric_name -> float
    """
    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)

    return metrics


def log_confusion_matrix(y_true, y_pred, model_name):
    """
    Generate and log a confusion matrix plot to MLflow.

    Why log this?
    Metrics like accuracy can hide problems.
    e.g. a model that always predicts "approved" gets 74% accuracy
    but the confusion matrix reveals it never predicts "denied".
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["Denied", "Approved"],
        yticklabels=["Denied", "Approved"]
    )
    ax.set_title(f"Confusion Matrix — {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()

    mlflow.log_figure(fig, f"confusion_matrix_{model_name}.png")
    plt.close(fig)


def log_feature_importance(model, feature_names, model_name):
    """
    Generate and log a feature importance plot to MLflow.

    Only applicable to tree-based models that expose feature_importances_.
    Skips silently for models that don't support it (e.g. AdaBoost variants).

    Why log this?
    Feature importance helps you understand what the model is relying on,
    catch data leakage, and prioritize feature engineering efforts.
    """
    if not hasattr(model, "feature_importances_"):
        print(f"  Skipping feature importance for {model_name} — not supported.")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(sorted_importances)), sorted_importances, color="steelblue")
    ax.set_xticks(range(len(sorted_features)))
    ax.set_xticklabels(sorted_features, rotation=45, ha="right")
    ax.set_title(f"Feature Importance — {model_name}")
    ax.set_ylabel("Importance Score")
    plt.tight_layout()

    mlflow.log_figure(fig, f"feature_importance_{model_name}.png")
    plt.close(fig)


def print_classification_report(y_true, y_pred, model_name):
    """
    Print a full classification report to console.
    Not logged to MLflow — this is for local developer visibility only.
    """
    print(f"\n  Classification Report — {model_name}:")
    print(classification_report(y_true, y_pred, target_names=["Denied", "Approved"]))