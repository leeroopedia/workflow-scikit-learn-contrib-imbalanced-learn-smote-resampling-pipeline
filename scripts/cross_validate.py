#!/usr/bin/env python3
"""
Run cross-validation on the SMOTE resampling pipeline.

Performs stratified k-fold cross-validation to get a robust estimate
of model performance. Resampling is applied correctly within each
training fold to prevent data leakage.

Usage:
    python scripts/cross_validate.py
    python scripts/cross_validate.py --config config/default.yaml --cv 10
    python scripts/cross_validate.py --scoring f1
    python scripts/cross_validate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preparation import prepare_data
from src.pipeline.builder import build_pipeline
from src.training.trainer import cross_validate_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=None,
        help="Number of cross-validation folds (overrides config)",
    )
    parser.add_argument(
        "--scoring",
        type=str,
        default=None,
        help="Scoring metric (overrides config). Examples: balanced_accuracy, f1, roc_auc",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Generate full dataset (no train/test split needed for CV)
    X_train, X_test, y_train, y_test = prepare_data(config)

    import numpy as np

    X_full = np.vstack([X_train, X_test])
    y_full = np.concatenate([y_train, y_test])

    pipeline = build_pipeline(config)

    cv_cfg = config.get("cross_validation", {})
    cv_folds = args.cv or cv_cfg.get("cv", 5)
    scoring = args.scoring or cv_cfg.get("scoring", "balanced_accuracy")

    results = cross_validate_pipeline(
        pipeline, X_full, y_full, cv=cv_folds, scoring=scoring
    )

    logger.info("=" * 60)
    logger.info("Cross-Validation Summary")
    logger.info("=" * 60)
    logger.info("Folds:        %d", cv_folds)
    logger.info("Scoring:      %s", scoring)
    logger.info("Test mean:    %.4f (+/- %.4f)", results["test_mean"], results["test_std"])
    logger.info("Train mean:   %.4f (+/- %.4f)", results["train_mean"], results["train_std"])


if __name__ == "__main__":
    main()
