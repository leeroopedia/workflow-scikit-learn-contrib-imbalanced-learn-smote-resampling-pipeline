"""
Evaluation metrics for imbalanced classification.

Provides balanced accuracy, classification report, and confusion matrix
to assess model performance on imbalanced datasets where standard accuracy
is misleading.
"""

import logging
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate predictions using imbalance-aware metrics.

    Standard accuracy can be misleading on imbalanced datasets (e.g., a
    model that always predicts the majority class achieves high accuracy).
    This function reports balanced accuracy and per-class metrics instead.

    Args:
        y_true: Ground truth labels of shape (n_samples,).
        y_pred: Predicted labels of shape (n_samples,).

    Returns:
        Dictionary containing:
            - balanced_accuracy: Mean of per-class recall values.
            - confusion_matrix: Array of shape (n_classes, n_classes).
            - classification_report: Formatted string with per-class metrics.
    """
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred)

    logger.info("Evaluation Results:")
    logger.info("  Balanced Accuracy: %.4f", bal_acc)
    logger.info("  Confusion Matrix:\n%s", cm)
    logger.info("  Classification Report:\n%s", report)

    return {
        "balanced_accuracy": bal_acc,
        "confusion_matrix": cm,
        "classification_report": report,
    }
