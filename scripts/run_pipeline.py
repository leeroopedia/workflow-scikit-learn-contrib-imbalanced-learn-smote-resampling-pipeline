#!/usr/bin/env python3
"""
Run the SMOTE Resampling Pipeline end-to-end.

Generates an imbalanced dataset, builds a pipeline with the configured
SMOTE variant and classifier, trains it, and evaluates on a held-out
test set. Optionally runs cross-validation.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --config config/experiments/borderline_smote.yaml
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preparation import prepare_data
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.builder import build_pipeline
from src.training.trainer import cross_validate_pipeline, train_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path) as f:
        return yaml.safe_load(f)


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
    args = parser.parse_args()

    logger.info("Loading config from: %s", args.config)
    config = load_config(args.config)

    # Step 1: Data Preparation
    logger.info("=" * 60)
    logger.info("Step 1: Data Preparation")
    logger.info("=" * 60)
    X_train, X_test, y_train, y_test = prepare_data(config)

    # Steps 2-3: Sampler Selection & Pipeline Construction
    logger.info("=" * 60)
    logger.info("Steps 2-3: Sampler Selection & Pipeline Construction")
    logger.info("=" * 60)
    pipeline = build_pipeline(config)

    # Step 4: Model Training
    logger.info("=" * 60)
    logger.info("Step 4: Model Training")
    logger.info("=" * 60)
    pipeline = train_pipeline(pipeline, X_train, y_train)

    # Step 5: Prediction & Evaluation
    logger.info("=" * 60)
    logger.info("Step 5: Prediction & Evaluation")
    logger.info("=" * 60)
    y_pred = pipeline.predict(X_test)
    results = evaluate_predictions(y_test, y_pred)

    logger.info("Final balanced accuracy: %.4f", results["balanced_accuracy"])

    # Optional: Cross-validation
    cv_cfg = config.get("cross_validation", {})
    if cv_cfg.get("enabled", False):
        logger.info("=" * 60)
        logger.info("Running Cross-Validation")
        logger.info("=" * 60)
        # Rebuild an unfitted pipeline for cross-validation
        cv_pipeline = build_pipeline(config)
        # Combine train+test for full cross-validation
        import numpy as np

        X_full = np.vstack([X_train, X_test])
        y_full = np.concatenate([y_train, y_test])
        cv_results = cross_validate_pipeline(
            cv_pipeline,
            X_full,
            y_full,
            cv=cv_cfg.get("cv", 5),
            scoring=cv_cfg.get("scoring", "balanced_accuracy"),
        )
        logger.info(
            "CV balanced accuracy: %.4f (+/- %.4f)",
            cv_results["test_mean"],
            cv_results["test_std"],
        )

    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
