"""Tests for the SMOTE Resampling Pipeline."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preparation import generate_imbalanced_dataset, load_data_splits
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.builder import build_pipeline
from src.samplers.registry import create_sampler, list_samplers
from src.training.trainer import train_pipeline


def test_list_samplers():
    """All expected samplers should be registered."""
    samplers = list_samplers()
    assert "smote" in samplers
    assert "adasyn" in samplers
    assert "smote_enn" in samplers
    assert len(samplers) >= 9


def test_create_sampler():
    """Should create a SMOTE instance with specified parameters."""
    sampler = create_sampler("smote", {"k_neighbors": 3, "random_state": 0})
    assert type(sampler).__name__ == "SMOTE"
    assert sampler.k_neighbors == 3


def test_create_sampler_invalid():
    """Should raise ValueError for unknown sampler type."""
    with pytest.raises(ValueError, match="Unknown sampler type"):
        create_sampler("nonexistent")


def test_generate_imbalanced_dataset():
    """Should generate dataset with correct shape and imbalance."""
    X, y = generate_imbalanced_dataset(
        n_samples=200, n_features=5, n_informative=3, n_redundant=1,
        weights=[0.2, 0.8], random_state=42,
    )
    assert X.shape == (200, 5)
    assert y.shape == (200,)
    minority_count = (y == 0).sum()
    assert minority_count < 100  # Should be roughly 20%


def test_load_data_splits():
    """Should produce stratified train/test splits."""
    X, y = generate_imbalanced_dataset(n_samples=200, random_state=42)
    X_train, X_test, y_train, y_test = load_data_splits(X, y, test_size=0.25)
    assert len(X_train) == 150
    assert len(X_test) == 50


def test_build_and_train_pipeline():
    """Full pipeline should train and predict without errors."""
    config = {
        "sampler": {"type": "smote", "params": {"random_state": 42}},
        "classifier": {"type": "linear_svc", "params": {"dual": True, "random_state": 42}},
        "preprocessing": {"scale_features": True},
    }
    X, y = generate_imbalanced_dataset(
        n_samples=300, n_features=10, n_informative=8, n_redundant=1,
        weights=[0.15, 0.85], random_state=42,
    )
    X_train, X_test, y_train, y_test = load_data_splits(X, y)

    pipeline = build_pipeline(config)
    pipeline = train_pipeline(pipeline, X_train, y_train)
    y_pred = pipeline.predict(X_test)

    assert y_pred.shape == y_test.shape
    results = evaluate_predictions(y_test, y_pred)
    assert 0.0 <= results["balanced_accuracy"] <= 1.0


def test_evaluate_predictions():
    """Evaluation should return expected keys."""
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])
    results = evaluate_predictions(y_true, y_pred)
    assert "balanced_accuracy" in results
    assert "confusion_matrix" in results
    assert "classification_report" in results
