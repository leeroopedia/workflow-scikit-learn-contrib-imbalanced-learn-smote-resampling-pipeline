"""
Training and cross-validation for the resampling pipeline.

Handles fitting the imblearn Pipeline on training data and running
stratified cross-validation for robust evaluation.
"""

import logging
from typing import Any, Dict

import numpy as np
from imblearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

logger = logging.getLogger(__name__)


def train_pipeline(
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Pipeline:
    """Fit the pipeline on training data.

    During fit, sampler steps call fit_resample to balance the training
    data, transformer steps call fit_transform, and the final estimator
    calls fit on the processed data.

    Args:
        pipeline: Configured imblearn Pipeline from build_pipeline.
        X_train: Training features of shape (n_train, n_features).
        y_train: Training targets of shape (n_train,).

    Returns:
        The fitted pipeline.
    """
    logger.info("Training pipeline on %d samples...", len(X_train))
    pipeline.fit(X_train, y_train)
    logger.info("Pipeline training complete")
    return pipeline


def cross_validate_pipeline(
    pipeline: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    scoring: str = "balanced_accuracy",
) -> Dict[str, Any]:
    """Run stratified cross-validation on the full dataset.

    Uses sklearn's cross_validate with the imblearn Pipeline. Resampling
    is correctly applied only within each training fold, preventing
    synthetic samples from leaking into validation folds.

    Args:
        pipeline: Configured (unfitted) imblearn Pipeline.
        X: Full feature matrix of shape (n_samples, n_features).
        y: Full target array of shape (n_samples,).
        cv: Number of cross-validation folds.
        scoring: Scoring metric name (e.g., 'balanced_accuracy', 'f1',
                 'roc_auc').

    Returns:
        Dictionary with keys 'test_score', 'train_score', 'fit_time',
        'score_time', and summary statistics.
    """
    logger.info(
        "Running %d-fold cross-validation with scoring='%s'...", cv, scoring
    )

    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv_strategy,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )

    test_scores = results["test_score"]
    train_scores = results["train_score"]

    logger.info("Cross-validation results (%s):", scoring)
    logger.info("  Test scores:  %s", np.round(test_scores, 4))
    logger.info("  Test mean:    %.4f (+/- %.4f)", test_scores.mean(), test_scores.std())
    logger.info("  Train mean:   %.4f (+/- %.4f)", train_scores.mean(), train_scores.std())

    results["test_mean"] = test_scores.mean()
    results["test_std"] = test_scores.std()
    results["train_mean"] = train_scores.mean()
    results["train_std"] = train_scores.std()

    return results
