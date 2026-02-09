"""
Data preparation for imbalanced classification.

Handles generation of synthetic imbalanced datasets and train/test splitting
with stratified sampling to preserve class distributions.
"""

import logging
from collections import Counter
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def generate_imbalanced_dataset(
    n_samples: int = 1000,
    n_features: int = 20,
    n_informative: int = 15,
    n_redundant: int = 3,
    n_classes: int = 2,
    weights: Optional[list] = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic imbalanced classification dataset.

    Uses sklearn's make_classification with specified class weights to create
    a dataset with controlled imbalance ratio.

    Args:
        n_samples: Total number of samples.
        n_features: Total number of features.
        n_informative: Number of informative features.
        n_redundant: Number of redundant features.
        n_classes: Number of target classes.
        weights: List of class proportions (e.g., [0.1, 0.9] for 10% minority).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X, y) where X has shape (n_samples, n_features) and
        y has shape (n_samples,).
    """
    if weights is None:
        weights = [0.1, 0.9]

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_classes=n_classes,
        weights=weights,
        random_state=random_state,
    )

    distribution = Counter(y)
    logger.info("Generated dataset with %d samples, %d features", n_samples, n_features)
    logger.info("Class distribution: %s", dict(distribution))

    total = sum(distribution.values())
    for cls, count in sorted(distribution.items()):
        logger.info("  Class %d: %d samples (%.1f%%)", cls, count, 100 * count / total)

    return X, y


def load_data_splits(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into stratified train/test sets.

    Stratified splitting ensures both sets preserve the original class
    distribution, which is critical for imbalanced datasets.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        y: Target array of shape (n_samples,).
        test_size: Fraction of data reserved for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(
        "Train/test split: %d train, %d test (%.0f%% test)",
        len(X_train),
        len(X_test),
        test_size * 100,
    )
    logger.info("Train distribution: %s", dict(Counter(y_train)))
    logger.info("Test distribution:  %s", dict(Counter(y_test)))

    return X_train, X_test, y_train, y_test


def prepare_data(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full data preparation from config.

    Generates synthetic data and splits it according to the configuration.

    Args:
        config: Data configuration dictionary with keys matching
                generate_imbalanced_dataset and load_data_splits parameters.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    data_cfg = config.get("data", {})

    X, y = generate_imbalanced_dataset(
        n_samples=data_cfg.get("n_samples", 1000),
        n_features=data_cfg.get("n_features", 20),
        n_informative=data_cfg.get("n_informative", 15),
        n_redundant=data_cfg.get("n_redundant", 3),
        n_classes=data_cfg.get("n_classes", 2),
        weights=data_cfg.get("weights"),
        random_state=data_cfg.get("random_state", 42),
    )

    return load_data_splits(
        X, y,
        test_size=data_cfg.get("test_size", 0.2),
        random_state=data_cfg.get("random_state", 42),
    )
